import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, Out,
                    M, N, K,
                    stride_ba, stride_ma, stride_ka,
                    stride_bb, stride_kb, stride_nb,
                    stride_bo, stride_mo, stride_no,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x1_ptrs = X1 + pid_b * stride_ba + offs_m[:, None] * stride_ma + offs_k[None, :] * stride_ka
    x2_ptrs = X2 + pid_b * stride_bb + offs_k[:, None] * stride_kb + offs_n[None, :] * stride_nb

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    # Load entire A tile (BM x BK) and B tile (BK x BN) at once since K fits in BK
    a_mask = mask_m[:, None] & mask_k[None, :]
    b_mask = mask_k[:, None] & mask_n[None, :]
    a = tl.load(x1_ptrs, mask=a_mask, other=0.0)
    b = tl.load(x2_ptrs, mask=b_mask, other=0.0)

    # Manual matmul via 3D broadcast: (BM, BK, 1) * (1, BK, BN) -> (BM, BK, BN) -> sum over BK
    prod = a[:, :, None] * b[None, :, :]
    acc = tl.sum(prod, axis=1)

    result = tl.exp(acc)
    out_ptrs = Out + pid_b * stride_bo + offs_m[:, None] * stride_mo + offs_n[None, :] * stride_no
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, _, N = x2.shape

        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _bmm_exp_kernel[grid](
            x1, x2, out,
            M, N, K,
            x1.stride(0), x1.stride(1), x1.stride(2),
            x2.stride(0), x2.stride(1), x2.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BM=BM, BN=BN, BK=BK,
        )

        return out
