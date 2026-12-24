import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_abs_kernel(x1_ptr, x2_ptr, out_ptr,
                     B, M, K, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    num_m = tl.cdiv(M, BLOCK_M)
    per_b = num_m * num_n
    b = pid // per_b
    rem = pid % per_b
    pid_m = rem // num_n
    pid_n = rem % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x1_ptrs = x1_ptr + b * M * K + offs_m[:, None] * K + offs_k[None, :]
    x2_ptrs = x2_ptr + b * K * N + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    for k in range(0, K, BLOCK_K):
        mask_k = offs_k < K
        a = tl.load(x1_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float64)
        c = tl.load(x2_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0).to(tl.float64)
        acc += tl.sum(a[:, :, None] * c[None, :, :], axis=1)
        x1_ptrs += BLOCK_K
        x2_ptrs += BLOCK_K * N

    res = tl.abs(acc)
    out_ptrs = out_ptr + b * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res.to(out_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, batch_size, num_matrices, matrix_size):
        super(ModelNew, self).__init__()
        self.batch_size = batch_size
        self.num_matrices = num_matrices
        self.matrix_size = matrix_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        B, M, K = x1.shape
        _, K2, N = x2.shape
        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (B * triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _bmm_abs_kernel[grid](
            x1, x2, out, B, M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
