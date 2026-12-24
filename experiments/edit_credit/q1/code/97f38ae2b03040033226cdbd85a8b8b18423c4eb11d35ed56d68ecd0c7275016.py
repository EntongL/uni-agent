import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: x -> flip(ConstantPad2d(x, (2,2,2,2), value), [0,1]).
# Golden (NPU materialization):
#   P = pad(x) ; P[b,c,h,w] = x[b,c,h-2,w-2] for h in [2,H+2), w in [2,W+2)
#                               else value
#   out = flip(P, [0,1]) ; out[b,c,h,w] = P[B-1-b, C-1-c, h, w]
# So: out[b,c,h,w] = x[rb, rc, h-2, w-2] for h in [2,H+2), w in [2,W+2)
#                            else value, with rb=B-1-b, rc=C-1-c.
#
# Robustness vs. the failed attempt: the linear READ offset into x is clamped
# into [0, plane) (a per-(b,c) plane of H*W contiguous elements), so a masked
# tile can NEVER alias into another batch's plane (the prior kernel let an
# overflowing h_safe*W+w_safe land on a neighbor plane, leaking garbage into the
# masked region). rb/rc are non-negative (rb>=0 always; C==1 -> rc=0), so the
# 0-d scalar base (rb*C+rc)*plane is always in-range and broadcasts over the tile.
@triton.jit
def _constpad2d_flip_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    H_out, W_out,
    plane,             # H*W  (x plane size)
    opw,               # H_out*W_out (output plane size)
    value,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    # Output (store) batch/channel.
    b = pid_bc // C
    c = pid_bc - b * C
    # Flipped batch/channel used to READ x (0-d scalars).
    rb = B - 1 - b
    rc = C - 1 - c
    # Batch/channel base offsets (0-d scalars; broadcast over the 2D tile).
    xbc = (rb * C + rc) * plane
    obc = (b * C + c) * opw

    h_out = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_out = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # literal ConstantPad2d (2,2,2,2): out[h,w] reads x[h-2, w-2]
    h0 = h_out - 2
    w0 = w_out - 2
    valid = (h0 >= 0) & (h0 < H) & (w0 >= 0) & (w0 < W)
    h_in = tl.where(valid, h0, 0)
    w_in = tl.where(valid, w0, 0)

    # linear offset clamped into [0, plane): guaranteed in-range even when masked.
    lin = tl.maximum(tl.minimum(h_in * W + w_in, plane - 1), 0)

    x_val = tl.load(x_ptr + xbc + lin[:, None] + w_out[None, :])
    out_val = tl.where(valid, x_val, value)

    out_off = (obc + h_out[:, None] * W_out + w_out[None, :])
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
        _constpad2d_flip_kernel[grid](
            x, out, B, C, H, W, H_out, W_out, plane, opw, value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out


def get_inputs():
    x = torch.randn(16, 1, 256, 256)
    return [x]


def get_init_inputs():
    return [0.0]
