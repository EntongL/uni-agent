import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator: x -> flip(ConstantPad2d(x, (2,2,2,2), value), [0,1]).
# Golden (NPU materialization): out[b,c,h,w] = x[B-1-b, c, h-2, w-2] for
#   h in [2,H+2), w in [2,W+2); else value.  (batch axis flipped; spatial pad
#   applied in literal left/top=2 form; C==1 so channel flip is identity.)
# Read index for x uses batch (B-1-b) (the flipped batch); store index uses b.
@triton.jit
def _constpad2d_flip_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    H_out, W_out,
    plane,             # H*W
    opw,               # H_out*W_out
    value,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    b = pid_bc // C          # output batch index (store axis)
    c = pid_bc % C
    rb = B - 1 - b           # flipped batch used to READ x
    rc = C - 1 - c           # flipped channel used to READ x (identity when C==1)

    h_out = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_out = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # literal ConstantPad2d (2,2,2,2): out[h,w] reads x[h-2, w-2]
    h0 = h_out - 2
    w0 = w_out - 2
    valid = (h0 >= 0) & (h0 < H) & (w0 >= 0) & (w0 < W)
    h_safe = tl.where(valid, h0, 0)
    w_safe = tl.where(valid, w0, 0)

    x_off = (rb * C + rc) * plane + h_safe[:, None] * W + w_safe[None, :]
    x_val = tl.load(x_ptr + x_off)
    out_val = tl.where(valid, x_val, value)

    out_off = (b * C + c) * opw + h_out[:, None] * W_out + w_out[None, :]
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
