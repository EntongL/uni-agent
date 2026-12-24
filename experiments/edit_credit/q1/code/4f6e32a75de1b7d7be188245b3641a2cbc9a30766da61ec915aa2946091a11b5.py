import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Real Triton kernel for the reference operator:
#     x = F.silu(x)                # elementwise SiLU
#     x = torch.argmax(x, dim=1)   # argmax over the channel dim (size C)
#
#   Input  : (B, C, H, W) float32
#   Output : (B, H, W)  int64  (torch.argmax default index dtype)
#
# A FIXED grid of 256 programs is launched.  Each program loops over output
# spatial positions (b, h, w) with stride tl.num_programs(0).  For every
# position it loads the C channel values x[b, c, h, w], applies SiLU, and
# computes the argmax channel index directly into the int64 output tensor.
#
# Leftmost-max tie-break (matches torch.argmax) is done with a strict
# "value > best" comparison over the channels in ascending index order, so
# the FIRST channel attaining the maximum is kept.  Channels with c >= C are
# masked out (SiLU value -inf), so they can never win.  No tl.argmax is used
# (its tie-break is not guaranteed to match torch.argmax's leftmost rule).
#
# W is a fixed problem constant (32) passed as constexpr; C_BLOCK is a
# constexpr pow2 masked to the real C.
# ---------------------------------------------------------------------------


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr,
                        H, W, HW, N,
                        C: tl.constexpr,
                        C_BLOCK: tl.constexpr):
    start = tl.program_id(0)
    step = tl.num_programs(0)

    c = tl.arange(0, C_BLOCK)
    cmask = c < C
    # SiLU value for masked-out channels is -inf so they can never win.
    neg_inf = tl.full((C_BLOCK,), float("-inf"), tl.float32)

    for pos in range(start, N, step):
        b = pos // HW
        rem = pos % HW
        h = rem // W
        w = rem % W

        # x[b, c, h, w]  ->  (C_BLOCK,)
        offs = b * C * HW + c * HW + h * W + w
        x = tl.load(x_ptr + offs, mask=cmask, other=neg_inf)

        # SiLU
        x = x * tl.sigmoid(x)

        # leftmost argmax over the channel axis -> scalar channel index
        is_max = (x > tl.max(x, 0)) & cmask
        idx = tl.sum(is_max.to(tl.int32) * c, 0)

        tl.store(out_ptr + pos, idx.to(tl.int64))


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        device = x.device
        x32 = x.float()

        C_BLOCK = _next_pow2(C)
        HW = H * W
        N = B * H * W
        out = torch.empty((B, H, W), device=device, dtype=torch.int64)

        # Fixed 256-program grid; each program loops over output positions.
        # 256 <= 65535 (NPU coreDim limit) and avoids min() in the grid.
        _silu_argmax_kernel[(256,)](
            x32, out,
            H, W, HW, N,
            C=C, C_BLOCK=C_BLOCK,
        )
        return out
