import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_select_kernel(x_ptr, out_ptr, count_ptr, mask_value, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    sel = (x == mask_value) & mask
    sel_int = sel.to(tl.int32)
    prefix = tl.cumsum(sel_int, axis=0)
    out_offs = prefix - 1
    tl.store(out_ptr + out_offs, x, mask=sel)
    total = tl.sum(sel_int, axis=0)
    tl.store(count_ptr, total)


class ModelNew(nn.Module):
    def __init__(self, mask_value, identity_shape):
        super().__init__()
        self.mask_value = mask_value
        self.identity_shape = identity_shape

    def forward(self, x):
        n = x.numel()
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        count = torch.empty(1, dtype=torch.int32, device=x.device)
        BLOCK = 256
        grid = (1,)
        _masked_select_kernel[grid](
            x, out, count, self.mask_value, n, BLOCK=BLOCK,
        )
        return out[:count.item()]
