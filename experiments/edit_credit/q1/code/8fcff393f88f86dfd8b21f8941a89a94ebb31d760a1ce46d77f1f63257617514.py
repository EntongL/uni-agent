import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_flip_kernel(x_ptr, out_ptr,
                     B, C, H, W,
                     Hp, Wp,
                     pad_left, pad_top,
                     BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_bc = tl.program_id(1)

    ob = pid_bc // C
    oc = pid_bc % C
    ib = B - 1 - ob
    ic = C - 1 - oc
    inb = ib >= 0
    inc = ic >= 0
    inh = (pid_h >= pad_top) & (pid_h < pad_top + H)
    ih = pid_h - pad_top

    row_base_in = x_ptr + ((ib * C + ic) * H + ih) * W
    row_base_out = out_ptr + ((ob * C + oc) * Hp + pid_h) * Wp

    for w0 in tl.range(0, Wp, BLOCK_W):
        rw = w0 + tl.arange(0, BLOCK_W)
        iw = rw - pad_left
        inw = (iw >= 0) & (iw < W)
        iw_safe = tl.where(inw, iw, 0)
        mask = inw & inh & inb & inc
        xv = tl.load(row_base_in + iw_safe, mask=mask, other=0.0)
        tl.store(row_base_out + rw, xv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        pad_left, pad_right, pad_top, pad_bottom = 2, 2, 2, 2
        Bp = B + pad_left + pad_right
        Hp = H + pad_top + pad_bottom
        Wp = W + pad_left + pad_right
        out = torch.empty((Bp, C, Hp, Wp), device=x.device, dtype=x.dtype)
        out.fill_(self.pv)
        BLOCK_W = 256
        grid = (Hp, Bp * C)
        _pad_flip_kernel[grid](
            x, out,
            B, C, H, W,
            Hp, Wp,
            pad_left, pad_top,
            BLOCK_W,
        )
        return out


def get_inputs():
    x = torch.randn(16, 1, 256, 256)
    return [x]


def get_init_inputs():
    return [0.0]
