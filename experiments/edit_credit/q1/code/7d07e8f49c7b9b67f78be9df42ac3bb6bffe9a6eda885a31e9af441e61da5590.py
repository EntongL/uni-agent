import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_bitonic(x_ptr, out_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + row * BLOCK + offs)
    idx = tl.arange(0, BLOCK)
    # bitonic sort ascending; final stage must be ascending
    for k in tl.static_range(1, 8):
        for j in tl.static_range(0, k):
            k2 = 1 << (k - 1)
            stride = k2 << 1
            partner = offs ^ k2
            partner_mask = (offs % stride) < k2
            vp = tl.gather(v, partner, axis=0)
            ip = tl.gather(idx, partner, axis=0)
            # ascending when j is odd (j+1 even), descending when j is even
            ascending = (j % 2) == 1
            swap = tl.where(ascending, (vp < v), (vp > v))
            swap = tl.where(partner_mask, swap, 0)
            v = tl.where(swap, vp, v)
            idx = tl.where(swap, ip, idx)
    tl.store(out_ptr + row * BLOCK + offs, idx)


@triton.jit
def _gather_arange(sorted_idx_ptr, out_ptr, arange_start, arange_step, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    s = tl.load(sorted_idx_ptr + row * BLOCK + offs)
    val = arange_start + arange_step * s
    tl.store(out_ptr + row * BLOCK + offs, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, arange_start, arange_end, arange_step):
        super().__init__()
        self.input_dim = input_dim
        self.arange_start = arange_start
        self.arange_end = arange_end
        self.arange_step = arange_step

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last = shape[-1]
        rows = 1
        for d in shape[:-1]:
            rows = rows * d
        idx = torch.empty(rows, last, dtype=torch.int32, device=x.device)
        BLOCK = triton.next_power_of_2(last)
        _argsort_bitonic[(rows,)](x, idx, BLOCK=BLOCK, num_warps=4)
        out = torch.empty(rows, last, dtype=torch.int64, device=x.device)
        _gather_arange[(rows,)](idx, out, self.arange_start, self.arange_step,
                                BLOCK=BLOCK, num_warps=4)
        return out.reshape(shape[:-1] + (last,))
