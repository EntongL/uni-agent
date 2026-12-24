import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(
    X,
    OUT,
    add_scalar,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # histc(x + add_scalar, bins=10, min=0, max=1).
    # Per-bin atomics (order-independent) + per-element exact ATen classification
    # (float add, mul 10.0f, away-from-zero floor, clamp to 9).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    xf = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    # torch.add(x, scalar): ATen wraps the fp32 scalar as double -> fadd.rn(x, c)
    y = xf + add_scalar.to(tl.float32)

    # histc: int bin = std::floor((value - min_) * bins / (max_ - min_))
    # = floorf(y * 10.0f); ATen std::floor == away-from-zero, not floorf half-even.
    # fp32 mul by power-of-two 10.0f is exact -> fp32 bits == ATen double mul.
    z = y * 10.0
    zi = z.to(tl.int32, bitcast=True)
    sgn = zi & 0x80000000
    mag = (zi ^ sgn).to(tl.int32)
    magf = mag.to(tl.float32, bitcast=True)
    fl = tl.where(mag < 2147483648, magf.to(tl.int32), -1)
    rem = magf - fl.to(tl.float32)
    # away-from-zero: floor == trunc when rem==0; trunc+signbit when rem>0
    need = (rem > 0).to(tl.int32) & (zi < 0).to(tl.int32)
    idx = fl - need
    idx = tl.maximum(idx, 0)
    idx = tl.minimum(idx, 9)

    for b in tl.static_range(10):
        sel = tl.sum(tl.where(idx == b, 1, 0).to(tl.int32))
        if sel > 0:
            tl.atomic_add(OUT + b, sel.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        add_scalar = self.add_scalar
        if isinstance(add_scalar, torch.Tensor):
            add_scalar = add_scalar.item()
        out = torch.zeros(10, dtype=torch.float32, device=x.device)
        x = x.contiguous()
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _add_histc_kernel[grid](x, out, add_scalar, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
