import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, outer, inner, mid, BLOCK_MID: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.full([BLOCK_MID], float('inf'), dtype=tl.float32)
    for m in range(0, mid, BLOCK_MID):
        m_offsets = m + tl.arange(0, BLOCK_MID)
        mask = m_offsets < mid
        vals = tl.load(x_ptr + pid * mid + m_offsets, mask=mask, other=float('inf'))
        acc = tl.minimum(acc, vals)
    m_offsets = tl.arange(0, BLOCK_MID)
    mask = m_offsets < mid
    result = acc * acc
    tl.store(out_ptr + pid * mid + m_offsets, result, mask=mask)


def _launch(x, out, outer, inner, mid):
    BLOCK_MID = triton.next_power_of_2(mid)
    grid = (outer * inner,)
    _min_mul_kernel[grid](x, out, outer, inner, mid, BLOCK_MID=BLOCK_MID)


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
        _launch(x, out, outer, inner, mid)
        return out
