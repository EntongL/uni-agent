import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_elementwise(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    x_vals = tl.load(X + offs, mask=mask)
    y_vals = tl.sigmoid(x_vals)
    tl.store(OUT + offs, y_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        B, C, H, W = x.shape
        s1, s2 = self.shift_amount
        x = x.contiguous()

        # Perform roll via tensor slicing (data rearrangement)
        # Roll along dim 1 by s1: output[c] = input[(c-s1)%C]
        # Roll along dim 2 by s2: output[h] = input[(h-s2)%H]
        # Combined: out[b,c,h,w] = x[b, (c-s1)%C, (h-s2)%H, w]

        # For dim 1 roll by s1:
        #   out[..., c, ...] = x[..., (c-s1)%C, ...]
        #   c in [0, s1) -> x[C-s1+c, ...]  (wrap)
        #   c in [s1, C) -> x[c-s1, ...]    (shift)
        x_rolled_c = torch.cat([x[:, C - s1:, :, :], x[:, :C - s1, :, :]], dim=1) if s1 != 0 else x

        # For dim 2 roll by s2 on the result:
        #   out[..., h, ...] = x_rolled_c[..., (h-s2)%H, ...]
        #   h in [0, s2) -> x_rolled_c[H-s2+h, ...]
        #   h in [s2, H) -> x_rolled_c[h-s2, ...]
        x_rolled = torch.cat([x_rolled_c[:, :, H - s2:, :], x_rolled_c[:, :, :H - s2, :]], dim=2) if s2 != 0 else x_rolled_c

        x_rolled = x_rolled.contiguous()

        out = torch.empty_like(x_rolled)
        total = x_rolled.numel()
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _sigmoid_elementwise[grid](
            x_rolled, out, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
