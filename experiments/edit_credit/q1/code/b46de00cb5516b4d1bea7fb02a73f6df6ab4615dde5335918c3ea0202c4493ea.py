import torch
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(XPtr, OutPtr, HALF_LAST, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < HALF_LAST
    base = row * HALF_LAST
    x = tl.load(XPtr + base * 2 + cols, mask=mask, other=0.)
    x_gate = tl.load(XPtr + base * 2 + HALF_LAST + cols, mask=mask, other=0.)
    x = tl.maximum(x, 0.)
    x_gate = tl.maximum(x_gate, 0.)
    out = x * tl.sigmoid(x_gate)
    tl.store(OutPtr + base + cols, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        last = shape[-1]
        half_last = last // 2
        rows = 1
        for s in shape[:-1]:
            rows *= s
        out = torch.empty(tuple(shape[:-1]) + (half_last,), dtype=x.dtype, device=x.device)
        blk = 16
        _relu6_glu_kernel[(rows,)](x, out, half_last, BLOCK=blk)
        return out
