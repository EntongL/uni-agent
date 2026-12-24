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

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        mask_k = offs_k < K
        a_mask = mask_m[:, None] & mask_k[None, :]
        b_mask = mask_k[:, None] & mask_n[None, :]
        a = tl.load(x1_ptrs, mask=a_mask, other=0.0)
        b = tl.load(x2_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc)
        x1_ptrs += BK * stride_ka
        x2_ptrs += BK * stride_kb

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

        BM = max(triton.next_power_of_2(M), 16)
        BN = max(triton.next_power_of_2(N), 16)
        BK = max(triton.next_power_of_2(K), 16)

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
