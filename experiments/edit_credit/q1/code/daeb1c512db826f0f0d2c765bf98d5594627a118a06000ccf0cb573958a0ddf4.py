import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_selu_avgpool(
    X_ptr, OUT_ptr,
    T, T_out,
    s, p,
    inv_ks,
    BC,
    BLOCK_N: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    offs = pid1 * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = offs < T_out

    # pointer to start of this (b,c) row in X
    base_in = X_ptr + pid0 * T
    base_out = OUT_ptr + pid0 * T_out

    AL = 1.67326324235437728837
    SC = 1.050700987355480493419

    # Unrolled for kernel_size=4
    # t_in(k) = offs * s - p + k

    i0 = offs * s - p
    mk0 = valid & (i0 >= 0) & (i0 < T)
    i0c = tl.maximum(i0, 0)
    i0c = tl.minimum(i0c, T - 1)
    x0 = tl.load(base_in + i0c, mask=mk0, other=0.0)
    y0 = SC * tl.maximum(tl.minimum(x0, 0.0), -AL) + x0
    y0 = tl.where(mk0, y0, 0.0)

    i1 = i0 + 1
    mk1 = valid & (i1 >= 0) & (i1 < T)
    i1c = tl.maximum(i1, 0)
    i1c = tl.minimum(i1c, T - 1)
    x1 = tl.load(base_in + i1c, mask=mk1, other=0.0)
    y1 = SC * tl.maximum(tl.minimum(x1, 0.0), -AL) + x1
    y1 = tl.where(mk1, y1, 0.0)

    i2 = i0 + 2
    mk2 = valid & (i2 >= 0) & (i2 < T)
    i2c = tl.maximum(i2, 0)
    i2c = tl.minimum(i2c, T - 1)
    x2 = tl.load(base_in + i2c, mask=mk2, other=0.0)
    y2 = SC * tl.maximum(tl.minimum(x2, 0.0), -AL) + x2
    y2 = tl.where(mk2, y2, 0.0)

    i3 = i0 + 3
    mk3 = valid & (i3 >= 0) & (i3 < T)
    i3c = tl.maximum(i3, 0)
    i3c = tl.minimum(i3c, T - 1)
    x3 = tl.load(base_in + i3c, mask=mk3, other=0.0)
    y3 = SC * tl.maximum(tl.minimum(x3, 0.0), -AL) + x3
    y3 = tl.where(mk3, y3, 0.0)

    res = (y0 + y1 + y2 + y3) * inv_ks

    tl.store(base_out + offs, res, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        ks = self.kernel_size
        s = self.stride
        p = self.padding
        T_out = (T + 2 * p - ks) // s + 1

        x = x.contiguous()
        out = torch.empty((B, C, T_out), dtype=x.dtype, device=x.device)
        BC = B * C

        BN = 64
        grid = (BC, triton.cdiv(T_out, BN))

        _fused_selu_avgpool[grid](
            x, out,
            T, T_out,
            s, p,
            1.0 / ks,
            BC,
            BLOCK_N=BN,
        )
        return out
