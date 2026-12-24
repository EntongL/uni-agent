import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, condition, shift0, shift1,
                        B, H, Wd, BLOCK: tl.constexpr):
    # output[b, h, w] = where(v > cond, v, cond)
    #   where v = x[(b - shift0) mod B, (h - shift1) mod H, w]
    num_progs = tl.num_programs(0)
    total = B * H * Wd
    pid = tl.program_id(0)
    while pid < total:
        b = pid // (H * Wd)
        rem = pid % (H * Wd)
        h = rem // Wd
        ww = rem % Wd
        src_b = (b - shift0) % B
        src_h = (h - shift1) % H
        src_idx = (src_b * H + src_h) * Wd + ww
        v = tl.load(x_ptr + src_idx)
        r = tl.where(v > condition, v, condition)
        tl.store(out_ptr + pid, r)
        pid += num_progs


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B, H, Wd = x.shape
        BLOCK = 256
        grid = (BLOCK,)
        _where_roll_kernel[grid](
            x, out, self.condition_tensor, self.shift[0], self.shift[1],
            B, H, Wd, BLOCK=BLOCK,
        )
        return out
