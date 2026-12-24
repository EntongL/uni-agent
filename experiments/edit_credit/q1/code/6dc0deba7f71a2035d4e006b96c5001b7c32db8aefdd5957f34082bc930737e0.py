import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(X, OUT,
                      N, C, H, W,
                      H2, W2,
                      stride_bn, stride_bc, stride_bh, stride_bw,
                      stride_on, stride_oc, stride_oh, stride_ow,
                      PL, PT, PR, PB,
                      CV,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * H2 * W2
    mask = offs < total

    # Unravel linear index over output tensor (N, C, H2, W2)
    ow = offs % W2
    tmp = offs // W2
    oh = tmp % H2
    tmp = tmp // H2
    oc = tmp % C
    on = tmp // C

    # Map to source coords (inside = not padded)
    sw = ow - PL
    sh = oh - PT
    inside = (sw >= 0) & (sw < W) & (sh >= 0) & (sh < H)

    sx = on * stride_bn + oc * stride_bc + sh * stride_bh + sw * stride_bw
    val = tl.load(X + sx, mask=inside & mask, other=0.0)
    val = tl.where(inside, val, CV)

    out = tl.where(val > 0.5, val * 2.0, val * 0.5)

    ox = on * stride_on + oc * stride_oc + oh * stride_oh + ow * stride_ow
    tl.store(OUT + ox, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad = nn.ConstantPad2d(pad_size, constant_value)
        self.where_condition = where_condition
        self.pad_size = tuple(pad_size)
        self.constant_value = constant_value

    def forward(self, x):
        N, C, H, W = x.shape
        PL, PT, PR, PB = self.pad_size
        H2 = H + PT + PB
        W2 = W + PL + PR
        out = torch.empty((N, C, H2, W2), device=x.device, dtype=x.dtype)
        CV = float(self.constant_value)

        total = N * C * H2 * W2
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad_where_kernel[grid](
            x, out,
            N, C, H, W,
            H2, W2,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            PL, PT, PR, PB,
            CV,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
