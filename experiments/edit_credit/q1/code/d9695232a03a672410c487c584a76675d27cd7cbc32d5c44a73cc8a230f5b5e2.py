import torch
import triton
import triton.language as tl


@triton.jit
def _argsort(x_ptr, idx_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * BLOCK + offs)
    # Selection sort: for each rank r, find the position holding the r-th
    # smallest value and record its original index. No tl.gather is used so the
    # permutation stays valid on NPU Triton.
    for r in tl.static_range(BLOCK):
        mask = offs >= r
        masked_x = tl.where(mask, x, float("inf"))
        m = tl.min(masked_x)
        match = (x == m) & (offs >= r)
        cands = tl.where(match, offs, BLOCK)
        idx_r = tl.min(cands)
        tl.store(idx_ptr + row * BLOCK + r, idx_r)
        x = tl.where(offs == idx_r, float("inf"), x)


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
        idx = torch.empty(rows, last, dtype=torch.int64, device=x.device)
        BLOCK = triton.next_power_of_2(last)
        _argsort[(rows,)](x, idx, BLOCK=BLOCK, num_warps=4)
        idx = idx.reshape(shape[:-1] + (last,))
        arange_tensor = torch.arange(self.arange_start, self.arange_end,
                                     self.arange_step, device=x.device)
        return arange_tensor[idx]
