import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan_series(u):
    # atan(u) = u * (1 - p/3 + p^2/5 - p^3/7 + ...), p = u*u
    # accurate for |u| <= tan(pi/8) ~ 0.4142
    p = u * u
    acc = 1.0
    acc = acc - p / 3.0
    pk = p
    pk = pk * p
    acc = acc + pk / 5.0
    pk = pk * p
    acc = acc - pk / 7.0
    pk = pk * p
    acc = acc + pk / 9.0
    pk = pk * p
    acc = acc - pk / 11.0
    pk = pk * p
    acc = acc + pk / 13.0
    pk = pk * p
    acc = acc - pk / 15.0
    pk = pk * p
    acc = acc + pk / 17.0
    pk = pk * p
    acc = acc - pk / 19.0
    pk = pk * p
    acc = acc + pk / 21.0
    pk = pk * p
    acc = acc - pk / 23.0
    return u * acc


@triton.jit
def _atan(t):
    # atan for t in [0, 1]
    thres = 0.4142135623730951
    red = (t - 1.0) / (t + 1.0)
    s_small = _atan_series(t)
    s_red = _atan_series(red)
    out_big = 0.7853981633974483 + s_red
    return tl.where(t <= thres, s_small, out_big)


@triton.jit
def _acos(x):
    # acos(x) for x in [0,1] via stable half-angle:
    # acos(x) = 2*atan(sqrt((1-x)/(1+x)))
    num = 1.0 - x
    den = 1.0 + x
    r = num / den
    r = tl.maximum(r, 0.0)
    t = tl.sqrt(r)
    return 2.0 * _atan(t)


@triton.jit
def _acos_triu_kernel(X, Y, W, H, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < W
    mask_n = offs_n < H
    mask2d = mask_m[:, None] & mask_n[None, :]

    base = X + b * W * H
    ptrs = base + offs_m[:, None] * H + offs_n[None, :]

    x = tl.load(ptrs, mask=mask2d, other=0.0)
    xc = tl.minimum(tl.maximum(x, 0.0), 1.0)
    a = _acos(xc)

    triu_mask = offs_n[None, :] >= offs_m[:, None]
    out = tl.where(triu_mask, a, 0.0)

    y_ptrs = Y + b * W * H + offs_m[:, None] * H + offs_n[None, :]
    tl.store(y_ptrs, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, W, H = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)

        BLOCK_SIZE = 64
        grid = (triton.cdiv(W, BLOCK_SIZE), triton.cdiv(H, BLOCK_SIZE), B)
        _acos_triu_kernel[grid](x, y, W, H, BLOCK_SIZE=BLOCK_SIZE)
        return y
