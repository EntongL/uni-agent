import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr,
                        C: tl.constexpr, H, W,
                        HW, N,
                        BC: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for e in range(pid, N, npg):
        row = e // HW
        hw0 = e % HW
        h = hw0 // W
        w = hw0 % W

        c_off = tl.arange(0, BC)
        cmask = c_off < C
        offs = row * (C * H * W) + c_off * (H * W) + h * W + w
        v = tl.load(x_ptr + offs, mask=cmask, other=float("-inf"))
        v = v * tl.sigmoid(v)
        max_val = tl.max(v, axis=0)
        max_idx = tl.argmax(v, axis=0)
        tl.store(out_ptr + e, max_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=torch.int64)
        BC = triton.next_power_of_2(C)
        HW = H * W
        N = B * HW
        grid = (256,)
        _silu_argmax_kernel[grid](x, out, C, H, W, HW, N, BC=BC)
        return out
