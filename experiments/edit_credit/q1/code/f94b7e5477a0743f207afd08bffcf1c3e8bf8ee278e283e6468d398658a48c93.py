import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    B, C, H, W,
    pad_h, pad_w,
    value,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    Hp = H + 2 * pad_h
    Wp = W + 2 * pad_w
    HWp = Hp * Wp
    CHW = C * H * W
    HW = H * W

    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < N

    op = tl.where(mask, offs, 0).to(tl.int64)
    t = op % HWp
    w = t % Wp
    h = t // Wp
    bc = op // HWp
    c = bc % C
    b = bc // C

    iw = w - pad_w
    ih = h - pad_h
    inb = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    x_idx = (b * CHW + c * HW + ih * W + iw).to(tl.int64)
    x_val = tl.load(x_ptr + x_idx, mask=inb, other=0.0)
    w_val = tl.load(w_ptr + op, mask=mask, other=0.0)

    # mirror torch.addcmul(padded, w, padded): product then add padded value
    prod = x_val * w_val
    res = prod + x_val
    res = tl.where(inb, res, value)
    tl.store(out_ptr + op, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        # F.pad(x, (pw, pw, ph, ph)) pads width by pad_height and height by pad_width
        pad_h = self.pad_width
        pad_w = self.pad_height
        Hp = H + 2 * pad_h
        Wp = W + 2 * pad_w

        out = torch.empty((B, C, Hp, Wp), dtype=x.dtype, device=x.device)

        N = B * C * Hp * Wp
        BLOCK = 1024
        _pad_addcmul_kernel[(256,)](
            x, self.weight, out,
            B, C, H, W, pad_h, pad_w, self.value, N,
            BLOCK=BLOCK,
        )
        return out
