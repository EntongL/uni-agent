import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-channel tanh(x) then PReLU on a contiguous NCHW activation tensor.
#   ref: x = torch.tanh(x);  x = nn.PReLU(num_parameters=C)(x);  return x
#
# Reference semantics (derived from reference.py):
#   x_tanh[b,c,h,w] = tanh(x[b,c,h,w])
#   y[b,c,h,w]      = x_tanh if x_tanh > 0 else a[c] * x_tanh      (a = prelu.weight)
# nn.PReLU over a 4-D input reduces over the leading dims, so the negative part
# scales element-wise by a[c]; the weight index is exactly the channel c and is
# INDEPENDENT of batch b.  Hence one program owns one (batch, channel) spatial
# plane, NOT one channel across all batches (collapsing the batch axis misaligns
# every later channel plane and was the earlier numerical bug, rel_err ~ 3).
#
# Layout: contiguous NCHW memory maps x[b,c,h,w] -> flat (b*C + c)*HW + hw, so each
# (b,c) plane is one contiguous HW-element block.  One program per (b,c) plane
# (grid = N*C, a static value far below 65535).  The plane is walked in small
# BLOCK-element tiles; only the final tile is masked when HW is not a multiple of
# BLOCK.  BLOCK is a power of two, so tl.arange(0, BLOCK) is a constexpr arange
# (required by the Ascend Triton backend; a runtime-sized arange is rejected).
# base / c / a_c are scalars, so the masked-tail load/store stay vector ops.
#
# tanh is the clean scalar-multiply form (no sigmoid / no tanh intrinsic):
#   tanh(x) = 0.5 * ((1 - e) / (1 + e)),  e = exp(-2x).
# The where() selects the sign of tanh(x), which equals the sign of x (tanh(0)=0).

@triton.jit
def _tanh_prelu_plane(x_ptr, a_ptr, y_ptr,
                      C, HW,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)          # pid = b * C + c  (one (batch, channel) plane)
    c = pid % C
    base = pid * HW
    a_c = tl.load(a_ptr + c)
    offs = tl.arange(0, BLOCK)
    full = (HW // BLOCK) * BLOCK
    for i in tl.range(0, full, BLOCK):
        off = i + offs
        xv = tl.load(x_ptr + base + off)
        e2 = tl.exp(-2.0 * xv)
        t = 0.5 * ((1.0 - e2) / (1.0 + e2))
        yv = tl.where(t > 0.0, t, a_c * t)
        tl.store(y_ptr + base + off, yv)
    if full < HW:
        off = full + offs
        m = off < HW
        xv = tl.load(x_ptr + base + off, mask=m, other=0.0)
        e2 = tl.exp(-2.0 * xv)
        t = 0.5 * ((1.0 - e2) / (1.0 + e2))
        yv = tl.where(t > 0.0, t, a_c * t)
        tl.store(y_ptr + base + off, yv, mask=m)


def _block(hw):
    # Largest power of two <= hw, clamped to a conservative upper bound.  In this
    # workload hw == 1024 (H*W == 32*32) so this is exact; the clamp keeps any
    # smaller hw from requesting an oversized block while the masked tail covers
    # the remainder.  (hw is never a multiple of the block when hw < block, which
    # is precisely the masked-tail path.)
    b = 1
    while b * 2 <= hw and b < 64:
        b *= 2
    return b


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = int(num_parameters)
        self.prelu = nn.PReLU(self.num_parameters)

    def forward(self, x):
        a = self.prelu.weight
        if a.device != x.device:
            a = a.to(x.device)
        C = x.shape[1]
        HW = x.shape[2] * x.shape[3]
        N = x.numel() // (C * HW)
        y = torch.empty_like(x)
        _tanh_prelu_plane[(N * C,)](
            x, a, y, C, HW,
            BLOCK=_block(HW),
        )
        return y
