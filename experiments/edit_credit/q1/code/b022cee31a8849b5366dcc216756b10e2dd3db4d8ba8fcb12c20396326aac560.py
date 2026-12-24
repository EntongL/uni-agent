import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _scan_single(x_ptr, min_value, mask_value, sel_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=float('-inf'))
    x = tl.maximum(x, min_value)
    sel = (x == mask_value).to(tl.int32)
    idx = tl.cumsum(sel, 0) - sel
    tl.store(sel_ptr + offs, sel, mask=m)
    tl.store(out_ptr + idx, x, mask=m & (sel == 1))


@triton.jit
def _scan_sel(x_ptr, min_value, mask_value, sel_ptr, n, nprog, per, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * per
    end = tl.minimum(start + per, n)
    while start < end:
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < end
        x = tl.load(x_ptr + offs, mask=m, other=float('-inf'))
        x = tl.maximum(x, min_value)
        sel = (x == mask_value).to(tl.int32)
        tl.store(sel_ptr + offs, sel, mask=m)
        start += BLOCK_SIZE


@triton.jit
def _scan_cnt(sel_ptr, cnt_ptr, n, nprog, per, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.load(cnt_ptr)
    off0 = tl.arange(0, BLOCK_SIZE)
    s0 = tl.load(sel_ptr + pid * per + off0, mask=(pid * per + off0) < n, other=0)
    c0 = tl.cumsum(s0, 0) - s0
    tl.store(cnt_ptr + pid, c0, mask=(pid * per + off0) < n)
    off1 = tl.arange(0, 2 * BLOCK_SIZE)
    s1 = tl.load(sel_ptr + pid * per + off1, mask=(pid * per + off1) < n, other=0)
    c1 = tl.cumsum(s1, 0) - s1
    tl.store(cnt_ptr + pid, c1, mask=(pid * per + off1) < n)
    off2 = tl.arange(0, 4 * BLOCK_SIZE)
    s2 = tl.load(sel_ptr + pid * per + off2, mask=(pid * per + off2) < n, other=0)
    c2 = tl.cumsum(s2, 0) - s2
    tl.store(cnt_ptr + pid, c2, mask=(pid * per + off2) < n)
    off4 = tl.arange(0, 8 * BLOCK_SIZE)
    s4 = tl.load(sel_ptr + pid * per + off4, mask=(pid * per + off4) < n, other=0)
    c4 = tl.cumsum(s4, 0) - s4
    tl.store(cnt_ptr + pid, c4, mask=(pid * per + off4) < n)
    off8 = tl.arange(0, 16 * BLOCK_SIZE)
    s8 = tl.load(sel_ptr + pid * per + off8, mask=(pid * per + off8) < n, other=0)
    c8 = tl.cumsum(s8, 0) - s8
    tl.store(cnt_ptr + pid, c8, mask=(pid * per + off8) < n)
    tl.store(cnt_ptr + pid, total)


@triton.jit
def _compact(x_ptr, min_value, mask_value, sel_ptr, cnt_ptr, out_ptr, n, nprog, per, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = tl.load(cnt_ptr + pid)
    start = pid * per
    end = tl.minimum(start + per, n)
    while start < end:
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < end
        x = tl.load(x_ptr + offs, mask=m, other=float('-inf'))
        x = tl.maximum(x, min_value)
        sel = tl.load(sel_ptr + offs, mask=m, other=0)
        local = tl.cumsum(sel, 0) - sel
        tl.store(out_ptr + base + local, x, mask=m & (sel == 1))
        start += BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.reshape(-1)
        n = x.numel()
        dev = x.device
        out = torch.empty(0, device=dev, dtype=x.dtype)
        if n == 0:
            return out

        B = 1024
        nprog = min(256, triton.cdiv(n, B))
        nprog = max(nprog, 1)
        per = triton.cdiv(n, nprog)

        if per <= B:
            out = torch.empty(nprog * B, device=dev, dtype=x.dtype)
            sel = torch.empty(nprog * B, device=dev, dtype=torch.int32)
            _scan_single[(1,)](x, self.min_value, self.mask_value, sel, out, n, BLOCK_SIZE=B)
            return out
        else:
            sel = torch.empty(n, device=dev, dtype=torch.int32)
            cnt = torch.empty(nprog, device=dev, dtype=torch.int32)
            _scan_sel[(nprog,)](x, self.min_value, self.mask_value, sel, n, nprog, per, BLOCK_SIZE=B)
            _scan_cnt[(nprog,)](sel, cnt, n, nprog, per, BLOCK_SIZE=B)
            total = cnt[-1].item()
            if total == 0:
                return out
            out = torch.empty(total, device=dev, dtype=x.dtype)
            _compact[(nprog,)](x, self.min_value, self.mask_value, sel, cnt, out, n, nprog, per, BLOCK_SIZE=B)
            return out
