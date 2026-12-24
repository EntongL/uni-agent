import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_flat(x_ptr, y_ptr, n, d, r, m, BLOCK_SIZE: tl.constexpr):
    # Single Triton kernel computing the flattened operator output for any rank.
    #
    # x is a contiguous tensor of n elements; d is the size along the interleave axis
    # and r the repeat factor.  Output has n*r elements in the flattened order of the
    # operator, i.e. out[o] = tan(x[s]) with
    #   s = (o // (r*m)) * (d*m) + (o % d) * m + ((o // d) % m)
    # tan is realised as sin/cos via tl ops.  The integer index mapping covers every
    # input shape (scalar / 1-D / higher-D, any dim) in one flat pass.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (n * r)
    q = offs // (r * m)
    s = q * (d * m) + (offs % d) * m + ((offs // d) % m)
    xv = tl.load(x_ptr + s, mask=mask, other=0.0)
    tl.store(y_ptr + offs, tl.sin(xv) / tl.cos(xv), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        r = int(self.repeat_interleave_values)
        d = int(self.repeat_interleave_dim)
        shape = x.shape
        n = x.numel()
        out_shape = list(shape)
        out_shape[d] = shape[d] * r
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        if n == 0:
            return out
        if d == 0:
            m = 1
        else:
            m = 1
            for s in shape[d + 1:]:
                m = m * s
        grid = (triton.cdiv(n * r, 1024),)
        _repeat_interleave_tan_flat[grid](x, out, n, shape[d], r, m, BLOCK_SIZE=1024)
        return out
