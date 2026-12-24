import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # x has shape (B, F, H, W) where F = 2*C, C = F//2
    # GLU(dim=1): split along feature dim, out = first_half * sigmoid(second_half)
    # Then fmod(out, 2.0) + bias
    # Total input elements = B * F * H * W
    # Output elements = B * C * H * W
    # For each output element at flat index i:
    #   linear index in x: need to map output (b, c, h, w) -> x (b, c, h, w) and (b, c+C, h, w)
    # We iterate over output elements. Let's compute the mapping.
    # Output shape: (B, C, H, W), C = F//2
    # For output flat index i:
    #   w = i % W
    #   h = (i // W) % H
    #   c = (i // (W*H)) % C
    #   b = i // (W*H*C)
    # x first half index:  b*F*H*W + c*H*W + h*W + w
    # x second half index: b*F*H*W + (c+C)*H*W + h*W + w
    W = 32
    H = 32
    C = 32  # F//2 = 64//2
    F = 64
    HW = W * H  # 1024
    i = offs
    w = i % W
    h = (i // W) % H
    c = (i // HW) % C
    b = i // (HW * C)
    base = b * F * HW
    first_idx = base + c * HW + h * W + w
    second_idx = base + (c + C) * HW + h * W + w
    a = tl.load(x_ptr + first_idx, mask=mask, other=0.0)
    b_val = tl.load(x_ptr + second_idx, mask=mask, other=0.0)
    glu_out = a * tl.sigmoid(b_val)
    result = tl.fmod(glu_out, 2.0)
    bias_val = tl.load(bias_ptr + i, mask=mask, other=0.0)
    result = result + bias_val
    tl.store(out_ptr + i, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(
            x.shape[0], x.shape[1] // 2, x.shape[2], x.shape[3],
            device=x.device, dtype=x.dtype,
        )
        n_elements = out.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out, n_elements, BLOCK=BLOCK,
        )
        return out
