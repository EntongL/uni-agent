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
    ph, pw,
    value,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    Hp = H + 2 * ph
    Wp = W + 2 * pw
    HWp = Hp * Wp
    CHWp = C * Hp * Wp

    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < N

    op = tl.where(mask, offs, 0)
    t = op % HWp
    w = t % Wp
    h = t // Wp
    bc = op // HWp
    c = bc % C
    b = bc // C

    iw = w - pw
    ih = h - ph
    inb = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    x_idx = b * C * H * W + c * H * W + ih * W + iw
    x_val = tl.load(x_ptr + x_idx, mask=inb, other=0.0)
    w_val = tl.load(w_ptr + op, mask=mask, other=0.0)
    res = x_val + w_val * x_val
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
        pw = self.pad_width
        ph = self.pad_height
        Hp = H + 2 * ph
        Wp = W + 2 * pw

        out = torch.empty((B, C, Hp, Wp), dtype=x.dtype, device=x.device)

        N = B * C * Hp * Wp
        BLOCK = 1024
        _pad_addcmul_kernel[(256,)](
            x, self.weight, out,
            B, C, H, W, ph, pw, self.value, N,
            BLOCK=BLOCK,
        )
        return out
