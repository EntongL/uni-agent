import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, N, K,
                    stride_x1_b, stride_x1_m, stride_x1_k,
                    stride_x2_b, stride_x2_k, stride_x2_n,
                    stride_out_b, stride_out_m, stride_out_n,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    mask_m = rm < M
    mask_n = rn < N
    mask_k = rk < K

    x1_ptrs = x1_ptr + b * stride_x1_b + rm[:, None] * stride_x1_m + rk[None, :] * stride_x1_k
    x2_ptrs = x2_ptr + b * stride_x2_b + rk[:, None] * stride_x2_k + rn[None, :] * stride_x2_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x1_ptr.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x1_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        bmat = tl.load(x2_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, bmat, acc)
        x1_ptrs += BLOCK_K * stride_x1_k
        x2_ptrs += BLOCK_K * stride_x2_k

    acc = acc * 0.5

    out_ptrs = out_ptr + b * stride_out_b + rm[:, None] * stride_out_m + rn[None, :] * stride_out_n
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        B, M, K = x1.shape
        _, K2, N = x2.shape
        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16

        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bmm_div_kernel[grid](
            x1, x2, out,
            M, N, K,
            x1.stride(0), x1.stride(1), x1.stride(2),
            x2.stride(0), x2.stride(1), x2.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
