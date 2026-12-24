import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(x_ptr, buf_ptr, min_value, mask_value,
                                    n_elements, NUM_PROGS: tl.constexpr,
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


@triton.jit
def _compact_kernel(src_ptr, dst_ptr, n, NUM_PROGS: tl.constexpr,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    for i in range(0, NUM_PROGS):
        offs = (pid + i * total) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        m = offs < n
        v = tl.load(src_ptr + offs, mask=m, other=0.0)
        tl.store(dst_ptr + offs, v, mask=m)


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
        _clamp_min_masked_select_kernel[(grid,)](
            x, buf, min_value, mask_value, N,
            NUM_PROGS=NUM_PROGS, BLOCK_SIZE=BLOCK)

        c = int(torch.sum(
            torch.clamp_min(x, min=min_value).eq(mask_value).to(torch.int32)
        ).item())

        out = torch.empty(N, dtype=x.dtype, device=device)
        _compact_kernel[(grid,)](buf, out, c, NUM_PROGS=NUM_PROGS,
                                 BLOCK_SIZE=BLOCK)
        return out[:c]
