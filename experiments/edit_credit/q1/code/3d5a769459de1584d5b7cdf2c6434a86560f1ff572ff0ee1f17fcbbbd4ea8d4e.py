import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(x_ptr, out_ptr, cnt_ptr,
                                    min_value, mask_value, n_float,
                                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_float
    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    xc = tl.maximum(xv, min_value)
    sel = (xc == mask_value) & m
    # exclusive per-program prefix rank via a single strided atomic (in-order).
    # int scalar arithmetic is used so // and % are exact floor semantics.
    blk = pid * BLOCK_SIZE
    c_int = (blk / n_float).to(tl.int32)
    n_int = n_float.to(tl.int32)
    b_int = (blk % n_float).to(tl.int32)
    nblk = (n_int // BLOCK_SIZE) + ((n_int % BLOCK_SIZE > 0).to(tl.int32))
    c = c_int - tl.load(cnt_ptr + c_int)
    p0 = c * BLOCK_SIZE + b_int
    tl.store(cnt_ptr + c_int, c + 1)
    # gather kept values to their global row-major rank (order-independent).
    g = offs // BLOCK_SIZE
    p = tl.where(sel, p0 + (offs - g * BLOCK_SIZE), 0)
    tl.store(out_ptr + p, xc, mask=sel)
    # pid 0 publishes the compact length (host reads it to size the view).
    tot = (n_int // BLOCK_SIZE) * BLOCK_SIZE + (n_int % BLOCK_SIZE)
    nsel = tl.sum(tl.where(sel, 1, 0).to(tl.int32))
    if pid == 0:
        tl.store(cnt_ptr + nblk, tot - tl.load(cnt_ptr + nblk) + nsel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        device = x.device
        xc = x.contiguous().view(-1)
        N = xc.numel()
        BLOCK = 128
        n_float = float(N)
        nblk = (N + BLOCK - 1) // BLOCK
        cnt = torch.zeros(nblk + 1, dtype=torch.int32, device=device)
        out = torch.empty(N, dtype=xc.dtype, device=device)
        grid = (nblk,)
        _clamp_min_masked_select_kernel[grid](
            xc, out, cnt, float(self.min_value), float(self.mask_value),
            n_float, BLOCK_SIZE=BLOCK)
        c = int(cnt[nblk].item())
        return out[:c]
