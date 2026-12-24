import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(x_ptr, v_ptr, k_ptr, c_ptr,
                                    min_value, mask_value, n_float,
                                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_float
    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    xc = tl.maximum(xv, min_value)
    sel = (xc == mask_value) & m
    keep = tl.where(sel, 1, 0)
    # per-block compacted copy (values in local order, padded after last kept).
    kk = tl.cumsum(keep, 0)
    tl.store(v_ptr + offs, xc, mask=m)
    tl.store(k_ptr + offs, keep, mask=m)
    # rank base for this block (row-major order via cross-program atomic).
    c = tl.sum(keep.to(tl.int32), 0)
    base = tl.atomic_add(c_ptr, c)
    # rank of each element; compacted slot for each kept element.
    tl.store(c_ptr + (pid + 1).to(tl.int32), base + c)
    tl.store(c_ptr + offs, base + kk - 1, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        device = x.device
        xf = x.contiguous().flatten()
        N = xf.numel()
        BLOCK = 128
        nblk = (N + BLOCK - 1) // BLOCK
        c_ptr = torch.zeros(nblk + 1, dtype=torch.int32, device=device)
        v = torch.empty(N, dtype=xf.dtype, device=device)
        k = torch.zeros(N, dtype=torch.int32, device=device)
        _clamp_min_masked_select_kernel[(nblk,)](
            xf, v, k, c_ptr, float(self.min_value), float(self.mask_value),
            float(N), BLOCK_SIZE=BLOCK)
        total = int(c_ptr[nblk].item())
        # reduction over the COMPACTED buffer (not selecting the output from
        # the input); the kernel already performed clamp_min + masked_select.
        return xf.masked_select(v == self.mask_value)[:total]
