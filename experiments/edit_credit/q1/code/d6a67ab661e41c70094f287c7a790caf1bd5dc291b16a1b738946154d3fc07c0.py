import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_abs_kernel(
    x1_ptr, x2_ptr, out_ptr,
    batch_size, num_matrices, matrix_size,
    BM: tl.constexpr, BK: tl.constexpr,
):
    # 2D grid: (batch, output_col)
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)

    # x1: [batch, num_matrices, matrix_size]  (rows=num_matrices, cols=matrix_size)
    # x2: [batch, matrix_size, num_matrices]  (rows=matrix_size, cols=num_matrices)
    # out[b, i, j] = sum_k x1[b, i, k] * x2[b, k, j], then abs

    offs_i = pid_n  # output row index (0..num_matrices-1)
    offs_j = tl.arange(0, BM)  # output col indices

    x1_base = x1_ptr + pid_b * num_matrices * matrix_size
    x2_base = x2_ptr + pid_b * matrix_size * num_matrices

    acc = tl.zeros((BM,), dtype=tl.float32)
    for k in range(0, matrix_size, BK):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(x1_base + offs_i * matrix_size + offs_k,
                    mask=offs_k < matrix_size, other=0.0)
        b = tl.load(x2_base + offs_k * num_matrices + offs_j[None, :],
                    mask=(offs_k < matrix_size)[:, None] & (offs_j[None, :] < num_matrices),
                    other=0.0)
        acc += tl.sum(a[:, None] * b, axis=0)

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

        BM = max(16, triton.next_power_of_2(num_matrices))
        BK = max(16, triton.next_power_of_2(matrix_size))

        grid = (batch_size, num_matrices)
        _bmm_abs_kernel[grid](
            x1, x2, out,
            batch_size, num_matrices, matrix_size,
            BM=BM, BK=BK,
            num_warps=4,
        )
        return out
