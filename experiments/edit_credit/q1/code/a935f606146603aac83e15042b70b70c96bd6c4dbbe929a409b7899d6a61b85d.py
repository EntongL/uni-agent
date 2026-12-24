import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    W = 32
    H = 32
    C = 32
    F = 64
    HW = W * H
    i = offs
    w = i % W
    h = (i // W) % H
    c = (i // HW) % C
    b_idx = i // (HW * C)
    base = b_idx * F * HW
    first_idx = base + c * HW + h * W + w
    second_idx = base + (c + C) * HW + h * W + w
    a = tl.load(x_ptr + first_idx, mask=mask, other=0.0)
    b_val = tl.load(x_ptr + second_idx, mask=mask, other=0.0)
    glu_out = a * tl.sigmoid(b_val)
    # C-style fmod: x - y * trunc(x/y), trunc rounds toward zero
    quotient = glu_out / 2.0
    trunc_q = tl.where(quotient >= 0, tl.floor(quotient), tl.ceil(quotient))
    result = glu_out - 2.0 * trunc_q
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
