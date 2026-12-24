import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(
    x_ptr, out_ptr,
    B, C2, H, W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h_start = pid_h * BLOCK_H
    w_start = pid_w * BLOCK_W

    h_offsets = h_start + tl.arange(0, BLOCK_H)
    w_offsets = w_start + tl.arange(0, BLOCK_W)

    # mask for h and w
    h_mask = h_offsets < H
    w_mask = w_offsets < W
    mask2d = h_mask[:, None] & w_mask[None, :]

    # x shape: (B, 2*C2, H, W)
    # For channel c in [0, C2): first half is x[b, c, h, w], second half is x[b, c+C2, h, w]
    # x stride: x[b, c, h, w] is at x_ptr + b*(2*C2*H*W) + c*(H*W) + h*W + w
    stride_b = 2 * C2 * H * W
    stride_c = H * W
    stride_h = W

    acc = tl.full([BLOCK_H, BLOCK_W], float('-inf'), dtype=tl.float32)

    for c in range(C2):
        base = x_ptr + pid_b * stride_b + c * stride_c
        # load first half: (BLOCK_H, BLOCK_W)
        offsets_1 = base + h_offsets[:, None] * stride_h + w_offsets[None, :]
        a = tl.load(offsets_1, mask=mask2d, other=float('-inf'))
        # load second half
        offsets_2 = base + C2 * stride_c + h_offsets[:, None] * stride_h + w_offsets[None, :]
        b_val = tl.load(offsets_2, mask=mask2d, other=float('-inf'))
        # GLU: a * sigmoid(b_val)
        glu_val = a * tl.sigmoid(b_val)
        acc = tl.maximum(acc, glu_val)

    # store result
    out_base = out_ptr + pid_b * H * W
    out_offsets = out_base + h_offsets[:, None] * W + w_offsets[None, :]
    tl.store(out_offsets, acc, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        C2 = C // 2
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16

        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _glu_amax_kernel[grid](
            x, out,
            B, C2, H, W,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
