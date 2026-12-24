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
    Hp = H + 2 * pad_h
    Wp = W + 2 * pad_w
    HWp = Hp * Wp
    CHW = C * H * W
    HW = H * W

    # Fixed grid of 256 programs; each program loops over its tiles.
    # This avoids a masked tail region (no offs >= N), which is the robust
    # pattern for large elementwise tensors.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for start in range(pid * BLOCK, N, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N

        # Fully in-bounds coordinate decode (all branches finite; mask gates
        # the memory ops and the store).
        op = tl.where(mask, offs, 0)
        t = op % HWp
        w = t % Wp
        h = t // Wp
        bc = op // HWp
        c = bc % C
        b = bc // C

        iw = w - pad_w
        ih = h - pad_h
        inb = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

        x_idx = b * CHW + c * HW + ih * W + iw
        x_val = tl.load(x_ptr + x_idx, mask=inb, other=0.0)
        w_val = tl.load(w_ptr + op, mask=mask, other=0.0)

        # torch.addcmul(padded, w, padded) = w * padded + padded
        res = w_val * x_val + x_val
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
        # F.pad(x, (pw, pw, ph, ph)): pads the last dim (width) by pw and the
        # second-to-last dim (height) by ph.
        pad_h = self.pad_height
        pad_w = self.pad_width
        Hp = H + 2 * pad_h
        Wp = W + 2 * pad_w

        out = torch.empty((B, C, Hp, Wp), dtype=x.dtype, device=x.device)

        N = B * C * Hp * Wp
        BLOCK = 1024
        _pad_addcmul_kernel[(256,)](
            x.contiguous(), self.weight, out,
            B, C, H, W, pad_h, pad_w, self.value, N,
            BLOCK=BLOCK,
        )
        return out
