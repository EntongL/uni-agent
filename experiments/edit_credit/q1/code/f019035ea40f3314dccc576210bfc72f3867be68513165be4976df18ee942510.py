import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(x_ptr, buf_ptr, cnt_ptr, min_value,
                                    mask_value, n_elements,
                                    NUM_PROGS: tl.constexpr,
                                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)

    base = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    sel = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)

    for i in range(0, NUM_PROGS):
        offs = (pid + i * total) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m = offs < n_elements
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        xc = tl.maximum(x, min_value)
        s = (xc == mask_value) & m
        base = tl.where(s, xc, base)
        sel = sel | s

    n_sel = tl.sum(tl.where(sel, 1, 0).to(tl.int32))
    tl.atomic_add(cnt_ptr, n_sel)
    tl.store(buf_ptr + offs, base, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        device = x.device
        min_value = float(self.min_value)
        mask_value = float(self.mask_value)

        N = x.numel()
        BLOCK = 256
        NUM_PROGS = 256
        grid = max(1, triton.cdiv(N, BLOCK) // NUM_PROGS)

        buf = torch.empty(N, dtype=x.dtype, device=device)
        cnt = torch.zeros(1, dtype=torch.int32, device=device)
        _clamp_min_masked_select_kernel[(grid,)](
            x, buf, cnt, min_value, mask_value, N,
            NUM_PROGS=NUM_PROGS, BLOCK_SIZE=BLOCK)

        c = int(cnt.item())
        if c > 0:
            return torch.masked_select(buf, buf == mask_value)
        return buf.new_empty(0)
