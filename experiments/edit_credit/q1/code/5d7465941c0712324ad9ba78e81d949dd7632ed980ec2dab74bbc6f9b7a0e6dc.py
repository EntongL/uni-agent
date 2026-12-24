import torch
import triton
import triton.language as tl


@triton.jit
def _median_cos_kernel(x_ptr, out_ptr, N, HW, BLOCK_HW: tl.constexpr):
    # x: [N, C, HW] where C = 3 (channels), median over dim=1
    n = tl.program_id(0)
    base = x_ptr + n * 3 * HW
    # load the 3 channel slices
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
    out_ptr + n * HW + offs
    tl.store(out_ptr + n * HW + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0]
        C = shape[1]
        HW = 1
        for s in shape[2:]:
            HW *= s
        out = torch.empty((N, HW), dtype=x.dtype, device=x.device)
        BLOCK_HW = triton.next_power_of_2(HW)
        _median_cos_kernel[(N,)](x, out, N, HW, BLOCK_HW=BLOCK_HW)
        return out.reshape(shape[0], *shape[2:])
