import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr,
                        C: tl.constexpr, H, W,
                        HWM,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    hw0 = tl.program_id(1)

    h = hw0 // W
    w = hw0 % W

    base = x_ptr + row * (C * H * W)

    max_val = tl.full((), float("-inf"), tl.float32)
    max_idx = 0
    for c in tl.static_range(C):
        h_off = tl.arange(0, BLOCK_H)
        w_off = tl.arange(0, BLOCK_W)
        offs = c * HWM + h * H * W + h_off[:, None] * W + w_off[None, :]
        m = (h_off[:, None] < H) & (w_off[None, :] < W)
        v = tl.load(base + offs, mask=m, other=float("-inf"))
        v = v * tl.sigmoid(v)
        cmax = tl.max(v, axis=0)
        cmax = tl.max(cmax, axis=0)
        if cmax > max_val:
            max_val = cmax
            max_idx = c

    out = out_ptr + row * H * W + hw0
    tl.store(out, max_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=torch.int64)
        BH, BW = triton.next_power_of_2(H), triton.next_power_of_2(W)
        grid = (B, H * W)
        _silu_argmax_kernel[grid](x, out, C, H, W, H * W,
                                  BLOCK_H=BH, BLOCK_W=BW)
        return out
