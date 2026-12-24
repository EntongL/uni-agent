import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _constpad2d_flip_kernel(
    x_ptr, out_ptr,
    B, C, H, W,          # input dims
    H_out, W_out,        # padded output dims (H+4, W+4)
    plane,               # per-plane offset stride = H*W
    value,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    fb = B - 1 - (pid_bc // C)   # flip dim0
    fc = C - 1 - (pid_bc % C)    # flip dim1 (channel)

    h_out = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_out = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # original spatial coords after pad + flip
    h0 = h_out - (H + 1)
    w0 = w_out - (W + 1)

    valid = (h0 >= 0) & (h0 < H) & (w0 >= 0) & (w0 < W)
    h_safe = tl.where(valid, h0, 0)
    w_safe = tl.where(valid, w0, 0)

    x_off = (fb * C + fc) * plane + h_safe[:, None] * W + w_safe[None, :]
    x_val = tl.load(x_ptr + x_off)
    out_val = tl.where(valid, x_val, value)

    out_off = (fb * C + fc) * plane + h_out[:, None] * W_out + w_out[None, :]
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
        out = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B * C, triton.cdiv(H_out, BLOCK_H), triton.cdiv(W_out, BLOCK_W))
        _constpad2d_flip_kernel[grid](
            x, out, B, C, H, W, H_out, W_out, plane, value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out


def get_inputs():
    x = torch.randn(16, 1, 256, 256)
    return [x]


def get_init_inputs():
    return [0.0]
