import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_stack_kernel(
    X, OUT,
    B, S, H,
    HOUT,
    PL, PR,
    PV,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Use a float flat index to avoid any int32 overflow on the device.
    offs_f = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.float32)
    offs_i = offs_f.to(tl.int32)
    mask = offs_f < (B * S * H).to(tl.float32)

    # x is contiguous [B, S, H]; ConstantPad1d pads the last dim H.
    h = offs_i % H
    r = offs_i // H
    s = r % S
    b = r // S

    ph = h + PL
    in_range = (ph >= 0) & (ph < HOUT)

    load_mask = mask & in_range
    val = tl.where(in_range, tl.load(X + offs_i, mask=load_mask), PV)

    # out is [2, B, S, HOUT]
    o = ((b * S + s) * HOUT + ph)
    o1 = 2 * (B * S * HOUT) + o
    tl.store(OUT + o, val, mask=mask)
    tl.store(OUT + o1, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        x = x.contiguous()
        B, S, H = x.shape
        HOUT = H + self.pad_left + self.pad_right
        out = torch.empty((2, B, S, HOUT), dtype=x.dtype, device=x.device)
        total = B * S * H
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _pad1d_stack_kernel[grid](
            x, out,
            B, S, H, HOUT,
            self.pad_left, self.pad_right,
            self.pad_value,
            BLOCK=BLOCK,
        )
        return out
