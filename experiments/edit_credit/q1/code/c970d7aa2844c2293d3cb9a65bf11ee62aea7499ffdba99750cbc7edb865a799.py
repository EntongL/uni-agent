import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, total, mid, inner, BLOCK_MID: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    m_offsets = tl.arange(0, BLOCK_MID)
    m_mask = m_offsets < mid
    for idx in range(pid, total, num_progs):
        a = idx // inner
        rem = idx % inner
        base = a * (mid * inner) + rem
        ptrs = x_ptr + base + m_offsets * inner
        tile = tl.load(ptrs, mask=m_mask, other=float('inf'))
        m = tl.min(tile, axis=0)
        result = m * m
        tl.store(out_ptr + idx, result)


def _launch(x, out, total, mid, inner):
    BLOCK_MID = triton.next_power_of_2(mid)
    grid = (total,)
    _min_mul_kernel[grid](x, out, total, mid, inner, BLOCK_MID=BLOCK_MID)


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
        total = outer * inner
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        _launch(x, out, total, mid, inner)
        return out
