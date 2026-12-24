import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(X, Cond, Out, shift0, shift1, B, H, W, BLOCK: tl.constexpr):
    condition = tl.load(Cond)
    pid = tl.program_id(0)
    rows = B * H
    for base in range(0, rows, tl.num_programs(0)):
        row = base + pid
        if row < rows:
            b = row // H
            h = row % H
            src_b = (b - shift0) % B
            if src_b < 0:
                src_b = src_b + B
            src_h = (h - shift1) % H
            if src_h < 0:
                src_h = src_h + H
            col_base = src_b * H * W + src_h * W
            vals = tl.load(X + col_base + tl.arange(0, BLOCK))
            res = tl.where(vals > condition, vals, condition)
            dst = b * H * W + h * W
            tl.store(Out + dst + tl.arange(0, BLOCK), res)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        cond = self.condition_tensor.to(x.device)
        BLOCK = W
        _where_roll_kernel[(256,)](
            x, cond, out, self.shift[0], self.shift[1],
            B, H, W, BLOCK=BLOCK,
        )
        return out
