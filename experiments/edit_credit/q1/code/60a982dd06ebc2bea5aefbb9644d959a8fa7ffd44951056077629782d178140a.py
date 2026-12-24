import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr,
                       clip_value,
                       n_in, d0, d1,
                       dim,
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.arange(0, BLOCK)
    offs = pid * BLOCK + b
    mask = offs < n_in

    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)

    # offs is the flattened linear index in the clipped input tensor
    # (shape [d0, d1]). Decompose into (i, j).
    i = offs // d1
    j = offs % d1

    # 2D tile: row = block element (BLOCK), col = copy index (3).
    k = tl.arange(0, 3)
    if dim == 0:
        # output shape [3, d0, d1]; out[k, i, j] = x[i, j]
        out_off = (i * d1 + j)[:, None] + k[None, :] * (d0 * d1)
    else:
        # output shape [d0, 3, d1]; out[i, k, j] = x[i, j]
        out_off = (i * d1 + j)[:, None] + k[None, :] * d1

    val = x[:, None]
    omask = mask[:, None]
    tl.store(out_ptr + out_off, val, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        ndim = len(shape)
        n_in = x.numel()

        # compute input (d0, d1) extents for the 2-D contiguous layout
        d1 = shape[-1]
        d0 = n_in // d1

        out_shape = list(shape)
        out_shape.insert(self.stack_dimension, 3)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        dim = self.stack_dimension
        if ndim == 2:
            dim = 0 if self.stack_dimension == 0 else 1
        else:
            dim = 0 if self.stack_dimension <= 0 else 1

        BLOCK = 1024
        grid = (triton.cdiv(n_in, BLOCK),)
        _clip_stack_kernel[grid](
            x, out,
            self.clip_value,
            n_in, d0, d1,
            dim,
            BLOCK=BLOCK,
        )
        return out
