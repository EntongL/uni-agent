import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _constpad2d_flip_kernel(
    x_ptr, out_ptr,
    B, C, H, W,          # input spatial/leading dims
    H_out, W_out,        # padded output dims (H+4, W+4)
    C_stride, H_stride, W_stride,
    value,
    BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    fb = B - 1 - b          # flip dim0
    fc = C - 1 - tl.arange(0, BLOCK_C)   # flip dim1 (channel)

    h_out = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_out = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # original spatial coords after pad + flip
    h0 = h_out - (H + 1)
    w0 = w_out - (W + 1)

    # in-range window for the centered, non-flipped original tile
    valid = (h0 >= 0) & (h0 < H) & (w0 >= 0) & (w0 < W)
    h_safe = tl.where(valid, h0, 0)
    w_safe = tl.where(valid, w0, 0)

    x_off = fb * C_stride + fc[:, None, None] * C_stride \
        + h_safe[None, :, None] * H_stride + w_safe[None, None, :] * W_stride
    x_val = tl.load(x_ptr + x_off)
    out_val = tl.where(valid[None, :, :], x_val, value)

    out_off = b * C_stride + fc[:, None, None] * C_stride \
        + h_out[None, :, None] * H_stride + w_out[None, None, :] * W_stride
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
        out = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)

        C_stride = C * H * W
        H_stride = H * W
        W_stride = W

        BLOCK_C = triton.next_power_of_2(max(1, C))
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B, triton.cdiv(H_out, BLOCK_H), triton.cdiv(W_out, BLOCK_W))
        _constpad2d_flip_kernel[grid](
            x, out, B, C, H, W, H_out, W_out,
            C_stride, H_stride, W_stride, value,
            BLOCK_C=BLOCK_C, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out


def get_inputs():
    x = torch.randn(16, 1, 256, 256)
    return [x]


def get_init_inputs():
    return [0.0]
