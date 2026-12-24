import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr,
                        C: tl.constexpr, H, W,
                        HW, N):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    NEG = float("-inf")
    for e in range(pid, N, npg):
        row = e // HW
        hw0 = e % HW
        h = hw0 // W
        w = hw0 % W

        base = x_ptr + row * (C * H * W) + h * W + w

        max_val = NEG
        max_idx = 0
        for c in tl.static_range(C):
            v = tl.load(base + c * (H * W))
            v = v * tl.sigmoid(v)
            if c == 0 or v > max_val:
                max_val = v
                max_idx = c

        tl.store(out_ptr + e, max_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=torch.int64)
        HW = H * W
        N = B * HW
        grid = (256,)
        _silu_argmax_kernel[grid](x, out, C, H, W, HW, N)
        return out
