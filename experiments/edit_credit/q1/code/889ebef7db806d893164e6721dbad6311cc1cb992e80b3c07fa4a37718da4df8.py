import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_flat_kernel(
    X, OUT,
    B, Cin, H, W,
    ph1, pw1,
    H2, W2,
    radian_scaling,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    w = offs % W2
    t = offs // W2
    h = t % H2
    cin = t // H2 % Cin
    b = t // (H2 * Cin)

    h_in = h - ph1
    w_in = w - pw1

    inb = (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < W)
    src_idx = (b * Cin * H + cin * H + h_in) * W + w_in

    src = tl.load(X + src_idx, mask=inb, other=0.0)
    val = src * 0.017453292519943295 * radian_scaling

    tl.store(OUT + offs, val)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        B, Cin, H, W = x.shape
        pw1, pw2 = self.pad_width_1, self.pad_width_2
        ph1, ph2 = self.pad_height_1, self.pad_height_2
        H2 = H + ph1 + ph2
        W2 = W + pw1 + pw2

        x = x.contiguous()
        out = torch.empty((B, Cin, H2, W2), dtype=x.dtype, device=x.device)

        total = B * Cin * H2 * W2
        BLOCK_SIZE = 256
        _pad_deg2rad_flat_kernel[(triton.cdiv(total, BLOCK_SIZE),)](
            x, out,
            B, Cin, H, W,
            ph1, pw1,
            H2, W2,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
