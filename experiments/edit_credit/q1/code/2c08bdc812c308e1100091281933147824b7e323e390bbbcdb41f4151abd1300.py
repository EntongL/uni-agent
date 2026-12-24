import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_arange(x_ptr, out_ptr, arange_start, arange_step, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + row * BLOCK + offs)
    idx = tl.arange(0, BLOCK).to(tl.float32)
    # bitonic sort ascending over v, tracking the original index idx.
    # Each outer stage k merges pairs of k/2-sized runs; the last sub-step
    # (j = k-1) must be DESCENDING (vp > v) so the final merged run is ascending.
    for k in tl.static_range(1, 8):
        for j in tl.static_range(0, k):
            k2 = 1 << (k - 1)
            stride = k2 << 1
            partner = offs ^ k2
            partner_mask = (offs % stride) < k2
            vp = tl.gather(v, partner, axis=0)
            ip = tl.gather(idx, partner, axis=0)
            if j == k - 1:
                ascending = False
            else:
                ascending = (j % 2) == 0
            swap = tl.where(ascending, (vp < v), (vp > v))
            swap = swap & partner_mask
            v = tl.where(swap, vp, v)
            idx = tl.where(swap, ip, idx)
    val = arange_start + arange_step * idx
    tl.store(out_ptr + row * BLOCK + offs, val.to(tl.int32))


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
        out = torch.empty(rows, last, dtype=torch.int32, device=x.device)
        BLOCK = triton.next_power_of_2(last)
        _argsort_arange[(rows,)](x, out, self.arange_start, self.arange_step,
                                 BLOCK=BLOCK, num_warps=4)
        return out.reshape(shape[:-1] + (last,))
