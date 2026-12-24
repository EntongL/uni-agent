import os
import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (immutable reference.py):
#
#   x  : (B, C, H, W)  float32,  B=128, C=16, H=32, W=32
#   y  = PReLU(x, weight)                       # weight: (C,),  w = 0.25
#   out = F.normalize(y, p=2, dim=1)            # L2-normalize over channels (dim 1)
#   out[b,c,h,w] = y[b,c,h,w] / ( sqrt(C) * || y_{b,c,.,.} ||_2 )
#
# Kernel: one program per (b, h, w).  The C values of that (b,.,h,w) column are
# a contiguous 1-D run of length C, loaded/stored with 2-D blocks so the pointer
# is a base tensor + integer 2-D offset (block pointer, block mask).  The
# per-(b,h,w) L2 norm is invariant to the sqrt(C) factor, so it is computed once
# per (b,h,w) and the full 1/(sqrt(C)*norm) scalar is applied at store time.
# All math in fp32; no tl.dot; no min() in the grid; no triton.module; no
# __call__ override; forward returns a single contiguous (B,C,H,W) tensor.
# ---------------------------------------------------------------------------


@triton.jit
def _prelu_normalize_kernel(
    x_ptr, w_ptr, out_ptr,
    B, C, H, W,
    BC: tl.constexpr,   # >= C  (power of two)
    BH: tl.constexpr,   # >= H  (power of two)
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    off_c = tl.arange(0, BC)
    off_h = tl.arange(0, BH)

    # contiguous (b, ., h, w) column: base + (i*C + c) for i in [0,H), c in [0,C)
    base = x_ptr + (pid_b * C * H * W) + (pid_h * W + pid_w)
    col_off = off_h[:, None] * C + off_c[None, :]
    col_mask = (off_h[:, None] < H) & (off_c[None, :] < C)

    xv = tl.load(base + col_off, mask=col_mask, other=0.0).to(tl.float32)
    wv = tl.load(w_ptr + off_c, mask=off_c < C, other=0.0).to(tl.float32)

    # PReLU(x, w) = max(x,0) + w * max(-x,0)
    pos = tl.maximum(xv, 0.0)
    neg = tl.maximum(-xv, 0.0)
    y = pos + (wv[None, :] * neg)

    # L2 norm over the channel dim (dim 1) for this (b, h, w)
    norm = tl.sqrt(tl.sum(tl.sum(y * y, axis=1), axis=0))

    # normalize; sqrt(C) folded into the scalar, applied at store time
    yd = y / (norm * tl.sqrt(C.to(tl.float32)))

    obase = out_ptr + (pid_b * C * H * W) + (pid_h * W + pid_w)
    tl.store(obase + col_off, yd, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        w = self.prelu.weight
        B, C, H, W = x.shape
        out = torch.empty_like(x)

        BC = max(triton.next_power_of_2(max(int(C), 1)), 16)
        BH = max(triton.next_power_of_2(max(int(H), 1)), 16)
        _prelu_normalize_kernel[(B, H, W)](
            x, w, out,
            B, C, H, W,
            BC=BC, BH=BH,
        )
        return out
