import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_tan_kernel(
    X, OUT,
    n_out,
    R, C,
    r,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out
    row = offs // C
    col = offs - row * C
    src = row // r
    x = tl.load(X + src * C + col, mask=mask)
    y = tl.tan(x)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        x = x.contiguous()
        r = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)

        shape = list(x.shape)
        if dim == 0:
            C = 1
            for s in shape[1:]:
                C *= s
            R = shape[0]
            out_shape = [R * r] + shape[1:]
        else:
            R = 1
            for s in shape[:-1]:
                R *= s
            C = shape[-1]
            out_shape = shape[:-1] + [C * r]

        out = torch.empty(tuple(out_shape), dtype=x.dtype, device=x.device)
        n_out = out.numel()
        if n_out == 0:
            return out

        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)
        _ri_tan_kernel[grid](x, out, n_out, R, C, r, BLOCK_SIZE=BLOCK_SIZE)
        return out
