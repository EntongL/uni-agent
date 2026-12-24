import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_abs_kernel(x1_ptr, x2_ptr, out_ptr, K, N,
                    BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    b_pid = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_n = offs_n < N
    mask_k = offs_k < K

    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    for kk in range(0, K):
        a = tl.load(x1_ptr + (b_pid * K + kk) * N + offs_n, mask=mask_n, other=0.0)
        b = tl.load(x2_ptr + b_pid * K * N + kk * N + offs_k, mask=mask_k, other=0.0)
        acc += a[None, :] * b[:, None]

    acc = tl.abs(acc)
    out_ptrs = out_ptr + b_pid * K * N + offs_k[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=mask_k[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, batch_size, num_matrices, matrix_size):
        super(ModelNew, self).__init__()
        self.batch_size = batch_size
        self.num_matrices = num_matrices
        self.matrix_size = matrix_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if x1.dim() == 2:
            B = x1.shape[0]
            K = x1.shape[1] // self.num_matrices
            x1 = x1.reshape(B, K, self.num_matrices)
        if x2.dim() == 2:
            B = x2.shape[0]
            N = x2.shape[1] // self.matrix_size
            x2 = x2.reshape(B, self.matrix_size, N)

        B, K, N = x1.shape
        out = torch.empty((B, K, N), device=x1.device, dtype=x1.dtype)

        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_N = triton.next_power_of_2(N)

        grid = (B,)
        _bmm_abs_kernel[grid](
            x1, x2, out, K, N,
            BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N,
            num_warps=1,
        )
        return out
