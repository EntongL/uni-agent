import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(
    x_ptr, out_ptr,
    B, C, H, W2,
    BLOCK_H: tl.constexpr,
    BLOCK_W2: tl.constexpr,
):
    """
    x shape: (B, C, H, 2*W2)
    GLU(dim=-1): splits last dim into two W2 halves (contiguous)
      glu[b,c,h,w2] = x[b,c,h,w2] * sigmoid(x[b,c,h,w2+W2])
    amax(dim=1): out[b,h,w2] = max over c of glu[b,c,h,w2]
    out shape: (B, H, W2)
    """
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w2 = tl.program_id(2)

    h_start = pid_h * BLOCK_H
    w2_start = pid_w2 * BLOCK_W2

    h_offsets = h_start + tl.arange(0, BLOCK_H)
    w2_offsets = w2_start + tl.arange(0, BLOCK_W2)

    h_mask = h_offsets < H
    w2_mask = w2_offsets < W2
    mask2d = h_mask[:, None] & w2_mask[None, :]

    # x strides: x[b, c, h, w] where w in [0, 2*W2)
    # first half: w = w2 (in [0, W2))
    # second half: w = w2 + W2 (in [W2, 2*W2))
    stride_b = C * H * 2 * W2
    stride_c = H * 2 * W2
    stride_h = 2 * W2

    acc = tl.full([BLOCK_H, BLOCK_W2], float('-inf'), dtype=tl.float32)

    for c in range(C):
        base = x_ptr + pid_b * stride_b + c * stride_c
        # first half offset: h * stride_h + w2
        # second half offset: h * stride_h + (w2 + W2)
        offsets_1 = base + h_offsets[:, None] * stride_h + w2_offsets[None, :]
        offsets_2 = base + h_offsets[:, None] * stride_h + (w2_offsets[None, :] + W2)

        a = tl.load(offsets_1, mask=mask2d, other=float('-inf'))
        b_val = tl.load(offsets_2, mask=mask2d, other=float('-inf'))

        glu_val = a * tl.sigmoid(b_val)
        acc = tl.maximum(acc, glu_val)

    # store: out[b, h, w2] at out_ptr + b*(H*W2) + h*W2 + w2
    out_base = out_ptr + pid_b * H * W2
    out_offsets = out_base + h_offsets[:, None] * W2 + w2_offsets[None, :]
    tl.store(out_offsets, acc, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        W2 = W // 2
        out = torch.empty((B, H, W2), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W2 = 64

        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W2, BLOCK_W2))
        _glu_amax_kernel[grid](
            x, out,
            B, C, H, W2,
            BLOCK_H=BLOCK_H,
            BLOCK_W2=BLOCK_W2,
        )
        return out
