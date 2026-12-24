import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, condition, shift0, shift1,
                        B, H, W, BLOCK: tl.constexpr):
    # element: output[b, h, w] = where(v > cond, v, cond)
    #   where v = x[(b - shift0) mod B, (h - shift1) mod H, w]
    # x and out are contiguous [B, H, W]
    num_progs = tl.num_programs(0)
    total = B * H * W
    pid = tl.program_id(0)
    # loop tiles with tl.num_programs(0)
    while pid < total:
        b = pid // (H * W)
        rem = pid % (H * W)
        h = rem // W
        w = rem % W
        src_b = (b - shift0) % B
        src_h = (h - shift1) % H
        src_idx = (src_b * H + src_h) * W + w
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
        B, H, W = x.shape
        BLOCK = 256
        grid = (BLOCK,)
        _where_roll_kernel[grid](
            x, out, self.condition_tensor, self.shift[0], self.shift[1],
            B, H, W, BLOCK=BLOCK,
        )
        return out
