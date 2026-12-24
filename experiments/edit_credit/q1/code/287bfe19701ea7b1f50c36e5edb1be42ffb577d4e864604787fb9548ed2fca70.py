import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_flip_kernel(x_ptr, out_ptr,
                     B, C, H, W,
                     Bp, Cp, Hp, Wp,
                     value,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)

    ob = pid_bc // Cp
    oc = pid_bc % Cp

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W
    rh = h0 + tl.arange(0, BLOCK_H)
    rw = w0 + tl.arange(0, BLOCK_W)

    ih = rh - 2
    iw = rw - 2
    ib = B - 1 - ob
    ic = C - 1 - oc

    inb = ib >= 0
    inc = ic >= 0
    inh = (ih >= 0) & (ih < H)
    inw = (iw >= 0) & (iw < W)

    inx = x_ptr + ((ib * C + ic) * H + ih[:, None]) * W + iw[None, :]
    m2d = (inb & inc & inh[:, None] & inw[None, :])
    x = tl.load(inx, mask=m2d, other=0.0)
    res = tl.where(m2d, x, tl.full((BLOCK_H, BLOCK_W), value, x.dtype))

    optr = out_ptr + (((ob * Cp + oc) * Hp + rh[:, None]) * Wp + rw[None, :])
    tl.store(optr, res)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        Bp, Cp, Hp, Wp = B + 4, C + 4, H + 4, W + 4
        out = torch.empty((Bp, Cp, Hp, Wp), device=x.device, dtype=x.dtype)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (triton.cdiv(Hp, BLOCK_H), triton.cdiv(Wp, BLOCK_W), Bp * Cp)
        _pad_flip_kernel[grid](
            x, out,
            B, C, H, W,
            Bp, Cp, Hp, Wp,
            self.pv,
            BLOCK_H, BLOCK_W,
        )
        return out


def get_inputs():
    x = torch.randn(16, 1, 256, 256)
    return [x]


def get_init_inputs():
    return [0.0]
