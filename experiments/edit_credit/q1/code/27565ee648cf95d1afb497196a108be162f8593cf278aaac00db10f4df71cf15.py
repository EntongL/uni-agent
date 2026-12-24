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
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # Iterate over the source (B, S, H) region once and write both stacked
    # copies. Source column h maps to padded column ph = h + PL.
    total_src = B * S * H
    mask = offs < total_src

    h = offs % H
    r = offs // H
    s = r % S
    b = r // S

    ph = h + PL

    val = tl.load(X + offs, mask=mask)

    # flat index into one padded copy [B, S, HOUT]
    o = (b * S + s) * HOUT + ph
    # OUT layout: [2, B, S, HOUT]; second copy offset is B*S*HOUT
    copy_off = B * S * HOUT
    tl.store(OUT + o, val, mask=mask)
    tl.store(OUT + copy_off + o, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        x = x.contiguous()
        B, S, H = x.shape
        PL = self.pad_left
        PR = self.pad_right
        HOUT = H + PL + PR
        out = torch.empty((2, B, S, HOUT), dtype=x.dtype, device=x.device)
        # Pad columns: left [0, PL), right [PL+H, PL+H+PR).
        if PL > 0:
            out[:, :, :, :PL] = self.pad_value
        if PR > 0:
            out[:, :, :, PL + H:PL + H + PR] = self.pad_value
        total = B * S * H
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _pad1d_stack_kernel[grid](
            x, out,
            B, S, H, HOUT,
            PL, PR,
            self.pad_value,
            BLOCK=BLOCK,
        )
        return out
