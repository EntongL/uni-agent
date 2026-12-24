import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(
    x_ptr,
    out_ptr,
    B,
    L,
    H,
    Lout,
    pad_left,
    pad_value,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)  # b * Lout + l
    b = row // Lout
    l = row % Lout

    src_l = l - pad_left
    offs = tl.arange(0, BLOCK)
    hmask = offs < H

    valid = (src_l >= 0) & (src_l < L)
    x_off = (b * L + src_l) * H + offs
    val = tl.load(x_ptr + x_off, mask=valid & hmask, other=0.0)
    val = tl.where(valid, val, pad_value)

    for s in tl.static_range(2):
        out_off = ((s * B + b) * Lout + l) * H + offs
        tl.store(out_ptr + out_off, val, mask=hmask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, L, H = x.shape
        Lout = L + self.pad_left + self.pad_right
        out = torch.empty((2, B, Lout, H), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(max(1, H))
        grid = (B * Lout,)
        _diag_kernel[grid](
            x, out,
            B, L, H, Lout,
            self.pad_left,
            self.pad_value,
            BLOCK=BLOCK,
        )
        raise RuntimeError(
            "DIAG init pl={} pr={} pv={} B={} L={} H={} Lout={} outshape={}".format(
                self.pad_left, self.pad_right, self.pad_value, B, L, H, Lout,
                tuple(out.shape),
            )
        )
        return out
