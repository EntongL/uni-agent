import torch
import triton
import triton.language as tl


@triton.jit
def _median_cos_kernel(x_ptr, out_ptr, HW, BLOCK_HW: tl.constexpr):
    # x: [N, 3, HW], out: [N, HW]; median over the 3 channels then cos
    n = tl.program_id(0)
    base = x_ptr + n * 3 * HW
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    c0 = tl.load(base + 0 * HW + offs, mask=mask, other=0.0)
    c1 = tl.load(base + 1 * HW + offs, mask=mask, other=0.0)
    c2 = tl.load(base + 2 * HW + offs, mask=mask, other=0.0)
    # median of 3 = sum - min - max
    mn = tl.minimum(tl.minimum(c0, c1), c2)
    mx = tl.maximum(tl.maximum(c0, c1), c2)
    med = c0 + c1 + c2 - mn - mx
    result = tl.cos(med)
    tl.store(out_ptr + n * HW + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        HW = 1
        for s in shape[2:]:
            HW *= s
        out = torch.empty((N,) + tuple(shape[2:]), dtype=x.dtype, device=x.device)
        BLOCK_HW = triton.next_power_of_2(HW)
        _median_cos_kernel[(N,)](x, out, HW, BLOCK_HW=BLOCK_HW)
        return out
