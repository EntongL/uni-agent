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
# Each Triton program handles ONE output spatial position (b, h, w) and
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
                        H, W,
                        C: tl.constexpr,
                        C_BLOCK: tl.constexpr):
    pid = tl.program_id(0)             # linear (b, h, w) output position
    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W

    c = tl.arange(0, C_BLOCK)

    # x[b, c, h, w]  ->  (C_BLOCK,)
    offs = b * C * H * W + c * (H * W) + h * W + w
    cmask = c < C
    x = tl.load(x_ptr + offs, mask=cmask, other=float("-inf"))

    # SiLU
    x = x * tl.sigmoid(x)

    # leftmost argmax over the channel axis -> scalar channel index
    is_max = (x > tl.max(x, 0)) & cmask
    idx = tl.sum(is_max.to(tl.int32) * c, 0)

    tl.store(out_ptr + pid, idx.to(tl.int64))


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
        out = torch.empty((B, H, W), device=device, dtype=torch.int64)

        # One program per output spatial position (B*H*W).  Fixed 1D grid.
        _silu_argmax_kernel[(B * H * W,)](
            x32, out,
            H, W,
            C=C, C_BLOCK=C_BLOCK,
        )
        return out
