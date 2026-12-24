import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, mid, inner, BLOCK_MID: tl.constexpr, BLOCK_INNER: tl.constexpr):
    a = tl.program_id(0)
    base = a * (mid * inner)
    i_offsets = tl.arange(0, BLOCK_INNER)
    i_mask = i_offsets < inner
    m_offsets = tl.arange(0, BLOCK_MID)
    m_mask = m_offsets < mid
    # load the [BLOCK_MID, BLOCK_INNER] tile for row a
    ptrs = x_ptr + base + m_offsets[:, None] * inner + i_offsets[None, :]
    mask = m_mask[:, None] & i_mask[None, :]
    tile = tl.load(ptrs, mask=mask, other=float('inf'))
    m = tl.min(tile, axis=0)
    result = m * m
    tl.store(out_ptr + a * inner + i_offsets, result, mask=i_mask)


def _launch(x, out, outer, mid, inner):
    BLOCK_MID = triton.next_power_of_2(mid)
    BLOCK_INNER = triton.next_power_of_2(inner)
    grid = (outer,)
    _min_mul_kernel[grid](x, out, mid, inner, BLOCK_MID=BLOCK_MID, BLOCK_INNER=BLOCK_INNER)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        outer = shape[0]
        mid = shape[1]
        inner = 1
        for s in shape[2:]:
            inner *= s
        out = torch.empty((outer * inner,), dtype=x.dtype, device=x.device)
        _launch(x, out, outer, mid, inner)
        return out
