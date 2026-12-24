import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_tan_kernel(x_ptr, out_ptr,
                   n_src,
                   REPEAT,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # total output elements = n_src * REPEAT
    total = n_src * REPEAT
    mask = offs < total
    src_idx = offs // REPEAT
    x = tl.load(x_ptr + src_idx, mask=mask)
    s = tl.sin(x)
    c = tl.cos(x)
    y = s / c
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        repeat = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)
        ndim = x.dim()
        was_scalar = False
        if ndim == 0:
            x = x.reshape(1)
            was_scalar = True

        shape = list(x.shape)
        n_src = int(x.numel())

        # Output shape: element repeated `repeat` times consecutively along dim.
        out_shape = list(shape)
        out_shape[dim] = shape[dim] * repeat
        total = n_src * repeat

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ri_tan_kernel[grid](x_flat, out_flat, n_src, repeat, BLOCK_SIZE=BLOCK_SIZE)

        out = out.reshape(out_shape)
        if was_scalar:
            out = out.reshape(())
        return out
