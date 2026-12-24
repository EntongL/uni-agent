import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, N, half, C,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    k = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = k < N

    row = k // half          # which input row (r)
    col = k % half           # which output column (o) in [0, half)

    # flat index into x2d (shape (N_in, C)): x1 at (row, col), x2 at (row, col + half)
    x1 = tl.load(x_ptr + row * C + col, mask=mask, other=0.0)
    x2 = tl.load(x_ptr + row * C + col + half, mask=mask, other=0.0)

    x1 = tl.minimum(tl.maximum(x1, 0.0), 6.0)
    x2 = tl.minimum(tl.maximum(x2, 0.0), 6.0)

    sig = 1.0 / (1.0 + tl.exp(-x2))
    out = x1 * sig

    tl.store(out_ptr + k, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        C = shape[-1]
        half = C // 2
        x = x.contiguous()

        x2d = x.reshape(-1, C)  # (N_in, C); x1 = cols [0, half), x2 = cols [half, C)
        N = x2d.shape[0] * half  # number of output elements

        out = torch.empty((N,), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu6_glu_kernel[grid](x2d, out, N, half, C, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(shape[:-1] + (half,))
