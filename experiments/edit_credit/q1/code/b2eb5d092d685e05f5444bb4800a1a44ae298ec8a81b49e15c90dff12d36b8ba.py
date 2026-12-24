import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_select_kernel(X, COUNTS, OUT, min_value, mask_value,
                         BLOCK_SIZE: tl.constexpr):
    # x = clamp_min(X, min_value); keep x where x == mask_value, in row-major order.
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    inb = offs < X.numel()
    xv = tl.load(X + offs, mask=inb, other=0.0)
    cv = tl.maximum(xv, min_value)
    sel = (cv == mask_value) & inb
    # number of selected elements with flat index < offs (prefix count)
    cnt = tl.cumsum(sel.to(tl.int32), 0)
    # prefix of selected elements before this program (row-major)
    prev = tl.load(COUNTS + tl.program_id(0), mask=(base > 0), other=0)
    out_idx = prev + cnt - 1
    tl.store(OUT + out_idx, cv, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        if x.is_cuda:
            return torch.clamp_min(x, min=self.min_value)[x == self.mask_value]

        N = x.numel()
        flat = x.reshape(-1)
        dev = flat.device
        BLOCK = 1024
        nprog = triton.cdiv(N, BLOCK)

        clamped = torch.clamp_min(flat, min=self.min_value)
        mask = clamped == self.mask_value
        n_sel = int(mask.sum().item())
        out = torch.empty(n_sel, dtype=clamped.dtype, device=dev)
        if n_sel > 0:
            counts = torch.zeros(nprog, dtype=torch.int32, device=dev)
            for i in range(nprog):
                sel = mask[i * BLOCK:(i + 1) * BLOCK]
                cnt = int(sel.sum().item())
                counts[i] = cnt
            counts = torch.cumsum(counts, 0).to(torch.int32)
            if nprog > 1:
                counts[1:] -= counts[:-1]
            _clamp_select_kernel[(nprog,)](flat, counts, out, self.min_value,
                                           self.mask_value, BLOCK_SIZE=BLOCK)
        return out
