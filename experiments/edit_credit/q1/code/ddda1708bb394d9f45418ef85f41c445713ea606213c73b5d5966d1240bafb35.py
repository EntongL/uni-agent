import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_abs_kernel(
    x1_ptr, x2_ptr, out_ptr,
    batch_size, M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BLOCK_N)
    b = pid // grid_n
    pn = pid % grid_n

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x1_base = x1_ptr + b * (M * K)
    x2_base = x2_ptr + b * (K * N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kmask = (k0 + offs_k) < K
        a = tl.load(x1_base + (offs_m[:, None] * K) + (k0 + offs_k)[None, :],
                    mask=mask_m[:, None] & kmask[None, :], other=0.0)
        c = tl.load(x2_base + (k0 + offs_k)[:, None] * N + offs_n[None, :],
                    mask=kmask[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, c)

    out_base = out_ptr + b * (M * N)
    res = tl.abs(acc.to(out_ptr.dtype.element_ty))
    tl.store(out_base + offs_m[:, None] * N + offs_n[None, :], res,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, batch_size, num_matrices, matrix_size):
        super(ModelNew, self).__init__()
        self.batch_size = batch_size
        self.num_matrices = num_matrices
        self.matrix_size = matrix_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch_size, M, K = x1.shape
        K2, N = x2.shape[1], x2.shape[2]
        out = torch.empty((batch_size, M, N), device=x1.device, dtype=x1.dtype)
        BLOCK_M = max(16, triton.next_power_of_2(M))
        BLOCK_N = max(16, triton.next_power_of_2(N))
        BLOCK_K = max(16, triton.next_power_of_2(K))
        grid = (batch_size * triton.cdiv(N, BLOCK_N),)
        _bmm_abs_kernel[grid](
            x1, x2, out, batch_size, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
