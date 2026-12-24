import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(x_ptr, buf_ptr, keep_ptr, cnt_ptr,
                                    min_value, mask_value, n_elements,
                                    NUM_PROGS: tl.constexpr,
                                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)

    # scan across the 256 strided positions, accumulating exclusive prefix
    # counts so that each kept element lands at its global (row-major) rank.
    base = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    sel = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    pos = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    prefix = 0

    for i in range(0, NUM_PROGS):
        offs = (pid + i * total) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m = offs < n_elements
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        xc = tl.maximum(x, min_value)
        s = (xc == mask_value) & m
        pos = tl.where(s, offs, pos)
        base = tl.where(s, xc, base)
        sel = sel | s
        prefix += tl.sum(tl.where(s, 1, 0).to(tl.int32))

    tl.store(buf_ptr + pos, base, mask=sel)
    tl.store(keep_ptr + pos, tl.where(sel, 1, 0).to(tl.int32), mask=sel)
    tl.store(cnt_ptr, prefix)


@triton.jit
def _compact_kernel(buf_ptr, keep_ptr, out_ptr, cnt_ptr,
                    NUM_PROGS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    c = tl.load(cnt_ptr)
    for i in range(0, NUM_PROGS):
        offs = (pid + i * total) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m = offs < c
        v = tl.load(buf_ptr + offs, mask=m, other=0.0)
        k = tl.load(keep_ptr + offs, mask=m, other=0)
        tl.store(out_ptr + offs, v, mask=m & (k == 1))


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
        keep = torch.empty(N, dtype=torch.int32, device=device)
        cnt = torch.zeros(1, dtype=torch.int32, device=device)
        _clamp_min_masked_select_kernel[(grid,)](
            x, buf, keep, cnt, min_value, mask_value, N,
            NUM_PROGS=NUM_PROGS, BLOCK_SIZE=BLOCK)

        c = int(cnt.item())
        out = torch.empty(N, dtype=x.dtype, device=device)
        _compact_kernel[(grid,)](buf, keep, out, cnt,
                                 NUM_PROGS=NUM_PROGS, BLOCK_SIZE=BLOCK)
        return out[:c]
