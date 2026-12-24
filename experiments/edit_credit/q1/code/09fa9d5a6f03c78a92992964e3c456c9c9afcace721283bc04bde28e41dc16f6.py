import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_abs_kernel(
    x1_ptr, x2_ptr, out_ptr,
    batch_size, num_matrices, matrix_size,
    BM: tl.constexpr,
):
    # grid: (batch, output_row)
    # out[b, i, j] = abs(sum_k x1[b, i, k] * x2[b, k, j])
    pid_b = tl.program_id(0)
    offs_i = tl.program_id(1)

    offs_j = tl.arange(0, BM)
    offs_k = tl.arange(0, BM)

    x1_base = x1_ptr + pid_b * num_matrices * matrix_size
    x2_base = x2_ptr + pid_b * matrix_size * num_matrices

    a = tl.load(x1_base + offs_i * matrix_size + offs_k,
                mask=offs_k < matrix_size, other=0.0)
    b = tl.load(x2_base + offs_k[:, None] * num_matrices + offs_j[None, :],
                mask=(offs_k < matrix_size)[:, None] & (offs_j < num_matrices)[None, :],
                other=0.0)
    acc = tl.sum(a[:, None] * b, axis=0)

    acc = tl.abs(acc)
    out_base = out_ptr + pid_b * num_matrices * num_matrices
    tl.store(out_base + offs_i * num_matrices + offs_j,
             acc.to(out_ptr.dtype.element_ty),
             mask=offs_j < num_matrices)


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

        # Block size covering both output and reduction dims, power of two.
        BM = triton.next_power_of_2(num_matrices + matrix_size)

        grid = (batch_size, num_matrices)
        _bmm_abs_kernel[grid](
            x1, x2, out,
            batch_size, num_matrices, matrix_size,
            BM=BM,
            num_warps=4,
        )
        return out
