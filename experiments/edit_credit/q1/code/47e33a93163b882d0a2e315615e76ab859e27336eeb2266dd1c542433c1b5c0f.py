import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, mid, inner, BLOCK_MID: tl.constexpr):
    a = tl.program_id(0)
    rem = tl.program_id(1)
    base = a * (mid * inner) + rem
    m_offsets = tl.arange(0, BLOCK_MID)
    m_mask = m_offsets < mid
    ptrs = x_ptr + base + m_offsets * inner
    tile = tl.load(ptrs, mask=m_mask, other=float('inf'))
    m = tl.min(tile, axis=0)
    result = m * m
    tl.store(out_ptr + a * inner + rem, result)


def _launch(x, out, outer, mid, inner):
    BLOCK_MID = triton.next_power_of_2(mid)
    grid = (outer, inner)
    _min_mul_kernel[grid](x, out, mid, inner, BLOCK_MID=BLOCK_MID)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        outer = shape[0]
        mid = shape[1]
        inner = int(torch.prod(torch.tensor(shape[2:])))
        out = torch.empty((outer * inner,), dtype=x.dtype, device=x.device)
        _launch(x, out, outer, mid, inner)
        return out
