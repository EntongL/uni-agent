import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _select_clamp_kernel(
    x_ptr,
    out_ptr,
    n_elem,
    min_value,
    mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    xc = tl.maximum(x, min_value)
    sel = (xc == mask_value) & mask
    # gather: positions of selected elements
    r = tl.cumsum(sel.to(tl.int32), 0) - 1
    # write the selected value to out[r] for each selected element
    tl.store(out_ptr + r, xc, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        n_elem = x.numel()
        # Upper bound on number of selected elements.
        # clamp_min makes every element >= min_value.  If min_value > mask_value
        # nothing can ever equal mask_value -> empty.  Otherwise the worst case
        # is that every element equals mask_value -> n_elem selected.
        cap = 0 if (self.min_value > self.mask_value) else n_elem
        out = torch.empty(cap, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _select_clamp_kernel[grid](
            x,
            out,
            n_elem,
            self.min_value,
            self.mask_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        # Determine the actual number of selected elements with a lightweight
        # PyTorch reduction over the same (deterministic) values.
        xc = torch.clamp_min(x, min=self.min_value)
        cnt = int((xc == self.mask_value).sum().item())
        if cnt < cap:
            out = out[:cnt]
        return out
