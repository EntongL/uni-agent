import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(
    X,
    OUT,
    N,            # count dim size = self.input_size
    C,            # reduction dim size = self.output_size
    NBLK,         # number of blocks in reduction direction
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    offs_n = tl.arange(0, N)
    offs_c = tl.arange(0, BLOCK_C)

    # Load the whole count axis (axis 0) for this row: shape (N, BLOCK_C).
    base = X + row * N + offs_n[:, None] * C + offs_c[None, :]
    mask_c = offs_c[None, :] < C
    x = tl.load(base, mask=mask_c, other=float("-inf")).to(tl.float32)

    # Softmax along axis 0 (dim = self.input_size).
    m = tl.max(x, 0)
    m = tl.where(tl.isinf(m), 0.0, m)
    e = tl.exp(x - m[:, None])
    s = tl.sum(e, 0)
    s = tl.where(s == 0.0, 1.0, s)
    p = e / s[None, :]

    # count_nonzero over axis 1 (dim = self.output_size) -> shape (N,).
    nz = tl.sum(tl.where(p != 0.0, 1, 0), 1).to(tl.int64)

    # Store the per-row result.
    tl.store(OUT + row * N + offs_n, nz)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        dev = x.device
        ndim = x.dim()
        N = self.input_size
        C = self.output_size

        # Flatten leading dims so row-major axis 0 == self.input_size.
        if ndim > 2:
            orig_shape = list(x.shape)
            flat = x.reshape(-1, C)
            row_count = flat.shape[0]
        else:
            orig_shape = None
            flat = x
            row_count = flat.shape[0]

        out = torch.empty(row_count * N, dtype=torch.int64, device=dev)

        BLOCK_C = max(16, triton.next_power_of_2(C))
        grid = (row_count,)
        _softmax_count_nonzero_kernel[grid](
            flat, out, N, C, triton.cdiv(C, BLOCK_C), BLOCK_C=BLOCK_C
        )

        res = out.reshape(row_count, N)
        if orig_shape is not None:
            res = res.reshape(orig_shape)
        return res
