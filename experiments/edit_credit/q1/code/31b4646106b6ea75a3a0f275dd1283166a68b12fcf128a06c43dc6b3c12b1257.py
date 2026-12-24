import torch
import triton
import triton.language as tl


@triton.jit
def _add_scalar_kernel(x_ptr, out_ptr, n, scalar, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + scalar, mask=mask)


@triton.jit
def _count_kernel(src_ptr, cnt_ptr, n, NB: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(src_ptr + offs, mask=mask, other=0.0)
    neg = x < 0.0
    ax = tl.where(neg, -x, x)
    bkt = (ax * NB).to(tl.int32)
    bkt = tl.where(neg, NB - 1 - bkt, bkt)
    bkt = tl.minimum(bkt, NB - 1)
    tl.atomic_add(cnt_ptr + bkt, 1, mask=mask)


@triton.jit
def _scan_kernel(cnt_ptr, start_ptr, NB: tl.constexpr):
    offs = tl.arange(0, NB)
    mask = offs < NB
    c = tl.load(cnt_ptr + offs, mask=mask, other=0)
    csum = tl.cumsum(c)
    tl.store(start_ptr + offs, csum - c, mask=mask)
    total = tl.sum(c)
    tl.store(start_ptr + NB, total)


@triton.jit
def _scatter_kernel(src_ptr, out_ptr, start_ptr, n, NB: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(src_ptr + offs, mask=mask, other=0.0)
    neg = x < 0.0
    ax = tl.where(neg, -x, x)
    bkt = (ax * NB).to(tl.int32)
    bkt = tl.where(neg, NB - 1 - bkt, bkt)
    bkt = tl.minimum(bkt, NB - 1)
    base = tl.load(start_ptr + bkt, mask=mask, other=0)
    rank = tl.atomic_add(start_ptr + bkt, 1, mask=mask)
    pos = base + rank
    tl.store(out_ptr + pos, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        flat = x.reshape(-1)
        add_out = torch.empty_like(flat)
        sorted_out = torch.empty_like(flat)

        BLOCK = 1024
        grid_add = triton.cdiv(n, BLOCK)
        _add_scalar_kernel[(grid_add,)](flat, add_out, n, self.scalar, BLOCK_SIZE=BLOCK)

        NB = 64
        cnt = torch.zeros(NB + 1, dtype=torch.int32, device=x.device)
        start = torch.zeros(NB + 1, dtype=torch.int32, device=x.device)

        grid_cnt = triton.cdiv(n, BLOCK)
        _count_kernel[(grid_cnt,)](add_out, cnt, n, NB, BLOCK_SIZE=BLOCK)
        _scan_kernel[(1,)](cnt, start, NB)
        _scatter_kernel[(grid_cnt,)](add_out, sorted_out, start, n, NB, BLOCK_SIZE=BLOCK)
        return sorted_out
