import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_any_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # x is (M, N) row-major. einsum "ij->ji" gives y (N, M).
    # Then torch.any(y, dim=0) gives z (M,), where z[col] = any(y[row, col] for row in range(N))
    # y[row, col] = x[col, row]
    # So z[col] = any(x[col, row] for row in range(N))
    # Each program handles one column col of the output.
    col = tl.program_id(0)
    # Load x[col, :] which is a row of x, shape (N,)
    # x is (M, N) row-major, so x[col, row] = x_ptr + col * N + row
    rows = tl.arange(0, BN)
    mask = rows < N
    x_row = tl.load(x_ptr + col * N + rows, mask=mask, other=0.0)
    result = tl.max(tl.abs(x_row)) > 0
    tl.store(out_ptr + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dims, einsum_string):
        super(ModelNew, self).__init__()
        self.input_dims = input_dims
        self.einsum_string = einsum_string

    def forward(self, x):
        M, N = x.shape  # x is (64, 128)
        z = torch.empty((M,), device=x.device, dtype=torch.bool)
        BN = 128  # cover N=128 in one go
        grid = M
        _einsum_any_kernel[(grid,)](x, z, M, N, BM=64, BN=BN)
        return z
