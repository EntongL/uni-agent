import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, Out, n_elem, out_total, clip_value,
                       pre, mid, post, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    x = tl.load(X + offs, mask=mask, other=0.0)
    c = tl.clamp(x, -clip_value, clip_value)

    # Decompose a flat element index into its position along the stacked
    # dimension (d in [0,3)) and the inner index within one channel.
    d = offs // (pre * mid)
    r = offs - d * (pre * mid)
    inner = r % mid

    # out[c][i0,...,i_{s-1}, c, i_{s+1},...,i_{D-1}] = clip(x)[i0,...,i_{D-1}]
    # out_flat = ((d*pre + r) * 3 + c) * mid + inner
    base = (d * pre + r) * 3 * mid + inner
    tl.store(Out + base, c, mask=mask)
    tl.store(Out + base + mid, c, mask=mask)
    tl.store(Out + base + 2 * mid, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        D = len(shape)
        n_elem = 1
        for s in shape:
            n_elem *= s

        s = int(self.stack_dimension)
        if s < 0:
            s += D
        pre = 1
        for i in range(s):
            pre *= shape[i]
        post = 1
        for i in range(s + 1, D):
            post *= shape[i]
        mid = post
        out_total = n_elem * 3

        out_shape = list(shape)
        out_shape.insert(s, 3)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _clip_stack_kernel[grid](x, out, n_elem, out_total,
                                 float(self.clip_value),
                                 pre, mid, post, BLOCK_SIZE=BLOCK_SIZE)
        return out
