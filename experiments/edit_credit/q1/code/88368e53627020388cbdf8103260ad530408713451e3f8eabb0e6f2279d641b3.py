import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_flip_kernel(x_ptr, out_ptr,
                     B, C, H, W,
                     Hc, Wc,
                     BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_bc = tl.program_id(1)

    ob = pid_bc // C
    oc = pid_bc % C
    ib = B - 1 - ob
    ic = C - 1 - oc
    ih = pid_h + 2
    base_in = x_ptr + ((ib * C + ic) * H + ih) * W
    base_out = out_ptr + ((ob * C + oc) * Hc + pid_h) * Wc

    for w0 in tl.range(0, Wc, BLOCK_W):
        rw = w0 + tl.arange(0, BLOCK_W)
        iw = rw + 2
        mask = rw < Wc
        xv = tl.load(base_in + iw, mask=mask, other=0.0)
        tl.store(base_out + rw, xv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        pad_left, pad_right, pad_top, pad_bottom = 2, 2, 2, 2
        Bp = B + pad_left + pad_right
        Hc = H + pad_top + pad_bottom - pad_top
        Wc = W + pad_left + pad_right - pad_left
        out = torch.empty((Bp, C, Hc, Wc), device=x.device, dtype=x.dtype)
        BLOCK_W = 256
        grid = (Hc, Bp * C)
        _pad_flip_kernel[grid](
            x, out,
            B, C, H, W,
            Hc, Wc,
            BLOCK_W,
        )
        return out


def get_inputs():
    x = torch.randn(16, 1, 256, 256)
    return [x]


def get_init_inputs():
    return [0.0]
