import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_abs_kernel(x1_ptr, x2_ptr, out_ptr,
                     batch_size, num_matrices, matrix_size,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (num_matrices * num_matrices)
    rem = pid % (num_matrices * num_matrices)
    i = rem // num_matrices
    j = rem % num_matrices

    offs_k = tl.arange(0, BLOCK_K)
    offs_i = tl.arange(0, BLOCK_M)
    offs_j = tl.arange(0, BLOCK_N)

    k_mask = offs_k < matrix_size
    a_ptrs = x1_ptr + b * num_matrices * matrix_size + i * matrix_size + offs_k
    a = tl.load(a_ptrs, mask=k_mask, other=0.0)

    b_ptrs = x2_ptr + b * matrix_size * num_matrices + offs_k * num_matrices + j
    bmat = tl.load(b_ptrs, mask=k_mask, other=0.0)

    acc = tl.sum(a * bmat, axis=0)
    acc = tl.abs(acc)

    out_offs = b * num_matrices * num_matrices + i * num_matrices + j
    tl.store(out_ptr + out_offs, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, batch_size, num_matrices, matrix_size):
        super(ModelNew, self).__init__()
        self.batch_size = batch_size
        self.num_matrices = num_matrices
        self.matrix_size = matrix_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch_size, num_matrices, matrix_size = x1.shape
        out = torch.empty((batch_size, num_matrices, num_matrices),
                          device=x1.device, dtype=x1.dtype)
        grid = (batch_size * num_matrices * num_matrices,)
        _bmm_abs_kernel[grid](
            x1, x2, out,
            batch_size, num_matrices, matrix_size,
            BLOCK_M=1, BLOCK_N=1, BLOCK_K=matrix_size,
            num_warps=1,
        )
        return out
