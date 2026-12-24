import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_gather_kernel(
    x_ptr,          # input tensor, shape (M, N)
    out_ptr,        # output tensor, shape (M, N)
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program handles a (BLOCK_M, BLOCK_N) tile of the output grid.
    # Reference semantics:
    #   xe = expm1(x)
    #   coords = meshgrid(arange(M), arange(N), indexing="ij")
    #   out[i, j] = xe[coords[0][i, j], coords[1][i, j]] = xe[i, j]
    # coords[0][i, j] == i and coords[1][i, j] == j, so the gather is the
    # identity; we still express it explicitly via the source element coords.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # gather source coordinates equal to the destination tile coordinates
    src_row = rm[:, None]          # coords[0] tile values
    src_col = rn[None, :]          # coords[1] tile values

    mask = (src_row < M) & (src_col < N)

    x_ptrs = x_ptr + src_row * N + src_col
    xe = tl.load(x_ptrs, mask=mask)
    val = tl.exp(xe) - 1.0         # expm1

    dst_row = rm[:, None]
    dst_col = rn[None, :]
    out_ptrs = out_ptr + dst_row * N + dst_col
    tl.store(out_ptrs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        M = self.input_shape[0]
        N = self.input_shape[1]
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _expm1_gather_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
