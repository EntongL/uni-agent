import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_cos_kernel(X_ptr, OUT_ptr,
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

    h_mask = h_offsets < H
    w_mask = w_offsets < W

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=X_ptr.dtype.element_ty)
    for c in range(C):
        # X layout: (B, C, H, W), stride: C*H*W, H*W, W, 1
        x_ptrs = X_ptr + pid_b * C * H * W + c * H * W + h_offsets[:, None] * W + w_offsets[None, :]
        mask = h_mask[:, None] & w_mask[None, :]
        vals = tl.load(x_ptrs, mask=mask, other=0.0)
        acc += vals

    acc = acc / C
    result = tl.cos(acc)

    out_ptrs = OUT_ptr + pid_b * H * W + h_offsets[:, None] * W + w_offsets[None, :]
    mask_out = h_mask[:, None] & w_mask[None, :]
    tl.store(out_ptrs, result, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, input_channels, kernel_size, stride, padding):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)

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
