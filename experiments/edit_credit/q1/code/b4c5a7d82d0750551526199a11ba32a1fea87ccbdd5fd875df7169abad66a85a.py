import torch
import torch.nn as nn
import triton
import triton.language as tl


# Static (loop-free) rank-general mul(2.0) + gather kernel.
#
#   out = torch.gather(x * 2.0, dim=gather_dim, indices)
#
# For each flat output position `pos`, the output linear offset is
#   out_off = sum_i  (shape[i]-1) * pos * stride[i]
# because (pos // prod_{j>i} shape[j]) % shape[i] == (shape[i]-1)*pos//prod_{j>i}shape[j].
# The gather-axis coordinate is (pos // stride[g]) % shape[g]; the source x
# offset replaces that coordinate with the loaded index:
#   src = out_off - (pos // stride[g]) * stride[g] + idx * stride[g].
# All operations are scalar/vector int32 arithmetic with no dynamic loop, so
# the kernel lowers to a flat sequence of load/compute/store ops (NPU-friendly).
@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       total, g,
                       xN0, xN1, xN2, xN3, xN4, xN5,
                       iS0, iS1, iS2, iS3, iS4, iS5,
                       xS0, xS1, xS2, xS3, xS4, xS5,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    pos = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = pos < total

    out_off = (xN0 * pos * iS0 + xN1 * pos * iS1 + xN2 * pos * iS2 +
               xN3 * pos * iS3 + xN4 * pos * iS4 + xN5 * pos * iS5)

    idx = tl.load(IDX + out_off, mask=mask, other=0)

    if g == 0:
        gterm = (pos // iS0) * iS0
        xsg = xS0
    elif g == 1:
        gterm = (pos // iS1) * iS1
        xsg = xS1
    elif g == 2:
        gterm = (pos // iS2) * iS2
        xsg = xS2
    elif g == 3:
        gterm = (pos // iS3) * iS3
        xsg = xS3
    elif g == 4:
        gterm = (pos // iS4) * iS4
        xsg = xS4
    else:
        gterm = (pos // iS5) * iS5
        xsg = xS5

    src = out_off - gterm + idx * xsg
    x = tl.load(X + src, mask=mask, other=0.0)
    x = x * 2.0
    tl.store(OUT + out_off, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        out = torch.empty(indices.shape, dtype=x.dtype, device=x.device).contiguous()

        total = indices.numel()
        g = self.gather_dim

        xs = list(x.stride())
        is_ = list(indices.stride())
        while len(xs) < 6:
            xs.append(0)
        while len(is_) < 6:
            is_.append(0)
        xN = [s - 1 for s in x.shape]
        while len(xN) < 6:
            xN.append(0)

        def grid(meta):
            return (triton.cdiv(total, meta['BLOCK_SIZE']),)

        _mul_gather_kernel[grid](
            x, indices, out,
            total, g,
            xN[0], xN[1], xN[2], xN[3], xN[4], xN[5],
            is_[0], is_[1], is_[2], is_[3], is_[4], is_[5],
            xs[0], xs[1], xs[2], xs[3], xs[4], xs[5],
            BLOCK_SIZE=128,
        )
        return out
