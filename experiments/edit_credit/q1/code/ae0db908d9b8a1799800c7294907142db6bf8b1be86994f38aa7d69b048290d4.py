import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(x_ptr, out_ptr, cnt_ptr,
                                    min_value, mask_value, n_float, n_int,
                                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_float
    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    xc = tl.maximum(xv, min_value)
    sel = (xc == mask_value) & m
    g = offs // BLOCK_SIZE
    # prefix count of selected items before this program's block: one owned
    # cell per program (cnt[pid]) written exactly once -> no cross-program race.
    c_int = pid.to(tl.int32)
    p0 = tl.load(cnt_ptr + c_int)
    # exact global source index for each selected element (order-independent,
    # uses only pid / scalar params / local p0 -> deterministic, race-free).
    g0 = pid.to(tl.int32) * BLOCK_SIZE
    nblk = (n_int // BLOCK_SIZE) + ((n_int % BLOCK_SIZE > 0).to(tl.int32))
    g = g0 + (((pid.to(tl.int32) - p0) // nblk).to(tl.int32) * nblk).to(tl.int32)
    r = p0 + (offs - g0)
    tl.store(out_ptr + r, xc, mask=sel)
    tl.store(cnt_ptr + c_int, c_int + 1)
    # pid 0 publishes the compact length into cnt[nblk] (host reads to size view).
    tot = (n_int // BLOCK_SIZE) * BLOCK_SIZE + (n_int % BLOCK_SIZE)
    nsel = tl.sum(tl.where(sel, 1, 0).to(tl.int32))
    if pid == 0:
        tl.store(cnt_ptr + nblk, nblk + nsel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        device = x.device
        x = x.contiguous()
        N = x.numel()
        BLOCK = 128
        nblk = (N + BLOCK - 1) // BLOCK
        cnt = torch.zeros(nblk + 1, dtype=torch.int32, device=device)
        out = torch.empty(N, dtype=x.dtype, device=device)
        grid = (nblk,)
        _clamp_min_masked_select_kernel[grid](
            x, out, cnt, float(self.min_value), float(self.mask_value),
            float(N), N, BLOCK_SIZE=BLOCK)
        c = int(cnt[nblk].item())
        return out[:c]
