import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X, OUT,
    B, Cin, H, W,
    ph1, pw1,
    W2,
    radian_scaling,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)   # padded-row index in [0, B*Cin*H2)

    # map padded row -> (b, cin, h)  ; layout (b, cin, h, w)
    h = row // (B * Cin)
    rem = row - h * (B * Cin)
    cin = rem // B
    b = rem - cin * B

    xrow_base = (b * Cin + cin) * H * W + h * W
    orow_base = row * W2

    offs = tl.arange(0, BLOCK_SIZE)
    in_w = (offs >= pw1) & (offs < pw1 + W)
    src_w = offs - pw1
    in_h = (h >= 0) & (h < H)

    mask = in_w & in_h
    src = tl.load(X + xrow_base + src_w, mask=mask, other=0.0)
    val = src * 0.017453292519943295 * radian_scaling

    tl.store(OUT + orow_base + offs, val, mask=offs < W2)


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

        total = B * Cin * H2
        BLOCK_SIZE = triton.next_power_of_2(W2)
        _pad_deg2rad_kernel[(total,)](
            x, out,
            B, Cin, H, W,
            ph1, pw1,
            W2,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
