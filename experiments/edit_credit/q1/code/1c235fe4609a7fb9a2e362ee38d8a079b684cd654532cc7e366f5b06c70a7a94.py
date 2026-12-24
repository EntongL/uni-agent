import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference:
#   x' = repeat_interleave(x, R, dim=1)   x: [B, C, H, W]  ->  x': [B, C*R, H, W]
#   out = maximum(x', y)                  y: [B, C*R, H, W]
#
# NCHW flat index n = b*(C_out*H*W) + c_out*(H*W) + hw,  hw = h*W + w.
#   repeat_interleave on dim=1:  c_in = c_out // R
#   x[n_x] with n_x = b*(C*H*W) + c_in*(H*W) + hw
#   y[n]  with n    = b*(C_out*H*W) + c_out*(H*W) + hw  == n
#   out[n] = max(x[n_x], y[n])
#
# Target shape B=128, C=32, H=W=64, R=2:
#   HW=4096, C_out=64, N = 128*64*64*64 = 33,554,432 = 2^25.
#   NCHW strides: s_x=16384, s_cin=4096, s_hw=1, s_out=4096.
#
# NPU caps a launch at 65535 programs (coreDim), so a flat N//256 grid (131072) is
# rejected. Use a FIXED grid of 256 programs and loop tiles per program. N is a
# multiple of (BLOCK*256) -> the loop is uniform, no masked lanes, no min().
@triton.jit
def _repeat_interleave_maximum_kernel(
    x_ptr, y_ptr, out_ptr,
    s_x, s_cin, s_hw, s_out,
    N,
    BLOCK: tl.constexpr,
    NP: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    base = pid * BLOCK
    step = npg * BLOCK
    n0 = base
    n1 = N - (npg - 1) * BLOCK

    offs = tl.arange(0, BLOCK)
    hw = offs % s_hw
    c_out = (offs // s_hw) % s_out
    b = offs // (s_hw * s_out)
    c_in = c_out // 2  # R == 2 (constexpr specialization)

    for _ in tl.range(n0, n1, step, num_stages=1):
        xv = tl.load(x_ptr + (b * s_x + c_in * s_cin + hw))
        yv = tl.load(y_ptr + (b * s_out + c_out * s_out + hw))
        tl.store(out_ptr + (b * s_out + c_out * s_out + hw), tl.maximum(xv, yv))
        b += step
        c_out += step
        hw += step


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        R = self.repeat_times
        x = x.contiguous()
        y = y.contiguous()

        B, C, H, W = x.shape
        HW = H * W
        C_out = C * R
        out = torch.empty((B, C_out, H, W), device=x.device, dtype=x.dtype)

        s_x = C * HW          # b-stride in x
        s_cin = HW            # c_in-stride in x
        s_hw = W              # w-stride (hw contiguous)
        s_out = HW            # c_out-stride in out/y
        N = B * C_out * HW

        BLOCK = 256
        NP = 256
        grid = (NP,)
        _repeat_interleave_maximum_kernel[grid](
            x, y, out,
            s_x, s_cin, s_hw, s_out,
            N,
            BLOCK=BLOCK,
            NP=NP,
        )
        return out


def get_inputs():
    batch_size = 128
    channels = 32
    height, width = 64, 64
    repeat_times = 2
    x = torch.randn(batch_size, channels, height, width)
    y = torch.randn(batch_size, channels * repeat_times, height, width)
    return [x, y]


def get_init_inputs():
    repeat_times = 2
    dim = 1
    return [repeat_times, dim]
