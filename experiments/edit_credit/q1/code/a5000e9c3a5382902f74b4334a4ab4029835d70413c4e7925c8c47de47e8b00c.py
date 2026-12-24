import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        N, C, H, W, HW,
                        SH, SW,
                        KH: tl.constexpr, KW: tl.constexpr,
                        BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    pid_n = tl.program_id(1)
    pid_c = tl.program_id(2)

    HW2 = H * W
    CHW = C * H * W
    CHWf = CHW.to(tl.float32)

    hw_off = tl.arange(0, BLOCK_HW)
    for base in range(pid, HW, nprog):
        hw = base + hw_off
        hw = tl.where(hw < HW2, hw, 0)
        oh = hw // W
        ow = hw % W
        ih = (oh + SH) % H
        iw = (ow + SW) % W
        for kh in tl.static_range(KH):
            for kw in tl.static_range(KW):
                val = tl.load(X + ((pid_n * C + pid_c) * H + (ih - kh)) * W + (iw - kw))
                # F.unfold flat layout: [n][hw][c][kh][kw], no batch stride
                out_idx = pid_n * CHWf + hw * CHWf + pid_c * (KH * KW) + kh * KW + kw
                tl.store(Out + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        N, C, H, W = x.shape
        SH = self.shift_amount
        SW = self.shift_amount
        KH, KW = self.kernel_size
        x = x.contiguous()
        HW = H * W
        out = torch.empty(N * HW * C * KH * KW, device=x.device, dtype=x.dtype)

        BLOCK_HW = 16
        n_hw = triton.cdiv(HW, BLOCK_HW)
        target = 65535 // (N * C)
        n_hw = n_hw if n_hw <= target else target
        grid = (n_hw, N, C)
        _roll_unfold_kernel[grid](x, out, N, C, H, W, HW, SH, SW, KH, KW,
                                  BLOCK_HW=BLOCK_HW)
        return out
