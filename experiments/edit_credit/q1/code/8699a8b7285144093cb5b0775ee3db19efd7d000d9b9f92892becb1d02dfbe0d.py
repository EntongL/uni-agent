import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _glu_abs_bias_kernel(X_ptr, BIAS_ptr, OUT_ptr,
                         B, C, H, W, C2,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # Compute multi-dimensional indices from flat output index
    w = offsets % W
    h = (offsets // W) % H
    c = (offsets // (W * H)) % C2
    b = offsets // (W * H * C2)

    # Linear index into x for the "a" part: x[b, c, h, w]
    x_a_idx = (b * C + c) * H * W + h * W + w
    # Linear index into x for the "g" part: x[b, c + C2, h, w]
    x_g_idx = (b * C + c + C2) * H * W + h * W + w

    a = tl.load(X_ptr + x_a_idx)
    g = tl.load(X_ptr + x_g_idx)

    # GLU: a * sigmoid(g)
    sigmoid_g = 1.0 / (1.0 + tl.exp(-g))
    glu_out = a * sigmoid_g

    # abs
    glu_out = tl.abs(glu_out)

    # bias: bias shape (C2, 1, 1) flattened -> bias[c]
    bias_val = tl.load(BIAS_ptr + c)

    out = glu_out + bias_val

    tl.store(OUT_ptr + offsets, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        C2 = C // 2
        x_contig = x.contiguous()
        bias_flat = self.bias.contiguous().view(-1)  # shape (C2,)

        out = torch.empty((B, C2, H, W), device=x.device, dtype=x.dtype)

        total_out = B * C2 * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)

        _glu_abs_bias_kernel[grid](
            x_contig, bias_flat, out,
            B, C, H, W, C2,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
