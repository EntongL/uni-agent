import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr,
                        C: tl.constexpr, H, W,
                        HW, HWB,
                        N,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for e in range(pid, N, npg):
        row = e // HW
        hw0 = e % HW
        h = hw0 // W
        w = hw0 % W

        base = x_ptr + row * (C * H * W)

        h_off = tl.arange(0, BLOCK_H)
        w_off = tl.arange(0, BLOCK_W)
        m = (h_off[:, None] < H) & (w_off[None, :] < W)

        max_val = tl.full((), float("-inf"), tl.float32)
        max_idx = 0
        for c in tl.static_range(C):
            offs = c * HWB + h * H * W + h_off[:, None] * W + w_off[None, :]
            v = tl.load(base + offs, mask=m, other=float("-inf"))
            v = v * tl.sigmoid(v)
            cmax = tl.max(v, axis=0)
            cmax = tl.max(cmax, axis=0)
            if cmax > max_val:
                max_val = cmax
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
        BH, BW = triton.next_power_of_2(H), triton.next_power_of_2(W)
        HW = H * W
        N = B * HW
        grid = (256,)
        _silu_argmax_kernel[grid](x, out, C, H, W, HW, HW, N,
                                  BLOCK_H=BH, BLOCK_W=BW)
        return out
