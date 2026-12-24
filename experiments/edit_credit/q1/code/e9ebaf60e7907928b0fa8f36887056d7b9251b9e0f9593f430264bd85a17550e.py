import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_cos_kernel(X, OUT,
                     B, C, H, W,
                     BLOCK_H: tl.constexpr,
                     BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    h_start = pid_h * BLOCK_H
    w_start = pid_w * BLOCK_W

    h_offsets = h_start + tl.arange(0, BLOCK_H)
    w_offsets = w_start + tl.arange(0, BLOCK_W)

    # Mask for boundary
    h_mask = h_offsets < H
    w_mask = w_offsets < W
    mask2d = h_mask[:, None] & w_mask[None, :]

    # Accumulate over channels
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=X.dtype.element_ty)
    for c in tl.range(0, C):
        # X layout: (B, C, H, W)
        # pointer for x[b, c, h, w]
        x_ptrs = X + (pid_b * C + c) * H * W + h_offsets[:, None] * W + w_offsets[None, :]
        x_vals = tl.load(x_ptrs, mask=mask2d, other=0.0)
        acc += x_vals

    acc = acc / C
    acc = tl.cos(acc)

    # OUT layout: (B, 1, H, W)
    out_ptrs = OUT + pid_b * H * W + h_offsets[:, None] * W + w_offsets[None, :]
    tl.store(out_ptrs, acc, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_channels, kernel_size, stride, padding):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16

        grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W), B)
        _mean_cos_kernel[grid](
            x, out,
            B, C, H, W,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
