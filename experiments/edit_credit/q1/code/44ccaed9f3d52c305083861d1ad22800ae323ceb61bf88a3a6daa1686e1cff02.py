import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_abs_bias_kernel(
    X_ptr, BIAS_ptr, OUT_ptr,
    B, C2, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)

    # total output elements = B * C2 * H * W
    # flat output index: ((b * C2 + c) * H + h) * W + w
    w = offs % W
    tmp = offs // W
    h = tmp % H
    tmp2 = tmp // H
    c = tmp2 % C2
    b = tmp2 // C2

    C = 2 * C2
    # input x_a: x[b, c, h, w] in (B, C, H, W)
    xa_idx = ((b * C + c) * H + h) * W + w
    # input x_b: x[b, c + C2, h, w]
    xb_idx = ((b * C + (c + C2)) * H + h) * W + w

    xa = tl.load(X_ptr + xa_idx)
    xb = tl.load(X_ptr + xb_idx)

    # GLU: xa * sigmoid(xb)
    sig = 1.0 / (1.0 + tl.exp(-xb))
    glu = xa * sig
    # abs
    glu = tl.abs(glu)
    # bias: shape (C2, 1, 1), flattened is just C2 elements, index by c
    bias_val = tl.load(BIAS_ptr + c)
    out = glu + bias_val

    tl.store(OUT_ptr + offs, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.C2 = in_features // 2
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        C2 = self.C2
        x = x.contiguous()
        bias = self.bias.contiguous()
        out = torch.empty((B, C2, H, W), device=x.device, dtype=x.dtype)
        total = B * C2 * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _glu_abs_bias_kernel[grid](
            x, bias, out,
            B, C2, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
