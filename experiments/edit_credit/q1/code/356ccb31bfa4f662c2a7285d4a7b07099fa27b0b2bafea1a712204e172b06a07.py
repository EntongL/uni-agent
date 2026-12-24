import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: x -> flip(ConstantPad2d(x, (2,2,2,2), value), [0,1]).
#   P = pad(x); P[b,c,h,w] = x[b,c,h-2,w-2] for h in [2,H+2), w in [2,W+2) else value
#   out = flip(P, [0,1]); out[b,c,h,w] = P[B-1-b, C-1-c, h, w]
#   => out[b,c,h,w] = x[rb, rc, h-2, w-2] (h in [2,H+2), w in [2,W+2)) else value,
#      with rb = B-1-b, rc = C-1-c (rb>=0 always; C==1 -> rc=0).
#
# The flip is performed IN-PLACE (no transpose / no intermediate copy). x is read
# with a single masked linear offset clamped into [0, plane) so masked reads can
# never alias into another plane (guaranteed-in-range masked load); the whole
# output tile is then materialized (interior = flipped x, pad ring = value).
@triton.jit
def _pad_flip_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    H_out, W_out,
    plane,            # H*W  (x plane size)
    opw,              # H_out*W_out (output plane size)
    value,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    b = pid_bc // C
    c = pid_bc - b * C
    rb = B - 1 - b                 # flipped batch READ index (0-d scalar)
    rc = C - 1 - c                 # flipped channel READ index (0-d scalar; 0 when C==1)
    xbc = (rb * C + rc) * plane    # 0-d scalar base; broadcast over the 2-D tile
    obc = (b * C + c) * opw        # 0-d scalar store base

    h_out = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_out = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    h0 = h_out - 2
    w0 = w_out - 2
    valid = (h0 >= 0) & (h0 < H) & (w0 >= 0) & (w0 < W)
    hl = tl.where(valid, h0, 0)
    wl = tl.where(valid, w0, 0)
    lin = tl.maximum(tl.minimum(hl * W + wl, plane - 1), 0)

    # single masked, guaranteed-in-range load (interior = x, masked -> value)
    x_val = tl.load(x_ptr + xbc + lin[:, None] + w_out[None, :], mask=valid[:, None], other=value)
    out_val = tl.where(valid, x_val, value)

    out_off = obc + h_out[:, None] * W_out + w_out[None, :]
    tl.store(out_ptr + out_off, out_val)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        value = float(self.padding_value)
        H_out = H + 4
        W_out = W + 4
        plane = H * W
        opw = H_out * W_out
        out = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B * C, triton.cdiv(H_out, BLOCK_H), triton.cdiv(W_out, BLOCK_W))
        _pad_flip_kernel[grid](
            x, out, B, C, H, W, H_out, W_out, plane, opw, value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out


def get_inputs():
    x = torch.randn(16, 1, 256, 256)
    return [x]


def get_init_inputs():
    return [0.0]
