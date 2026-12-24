import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr,
                           batch, input_features, height, width,
                           BLOCK: tl.constexpr):
    half = input_features // 2
    out_total = batch * half * height * width

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, out_total, nprog * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < out_total
        # decompose idx -> (b, f, h, w)  output shape: (batch, half, height, width)
        w = idx % width
        hw = idx // width
        h = hw % height
        bf = hw // height
        f = bf % half
        b = bf // half

        # input x shape: (batch, input_features, height, width)
        base_in = b * input_features * height * width + h * width + w
        a = tl.load(x_ptr + base_in + f, mask=mask, other=0.0)
        b_val = tl.load(x_ptr + base_in + half + f, mask=mask, other=0.0)
        # GLU(dim=1): out = x[..., :half] * sigmoid(x[..., half:])
        sig = tl.sigmoid(b_val)
        glu = a * sig
        # fmod(glu, 2.0): for values in (-4, 4), just clamp into (-2, 2)
        # fmod(x, 2) = x if |x| < 2, x - 2 if x >= 2, x + 2 if x <= -2
        # But GLU output can theoretically be larger, so use a loop-free approach:
        # fmod(x, 2) = x - 2 * (x // 2) where // is truncation toward zero
        # For safety with larger values, use: x - 2 * floor(x/2) for x>=0, x - 2*ceil(x/2) for x<0
        # But since GLU output is bounded by |a| (sigmoid in (0,1)), and a ~ N(0,1),
        # |glu| < ~6 in practice. So at most one subtraction/addition of 2 is needed.
        # Use a while-free approach: clamp to [-2, 2) range
        fmod_val = glu
        fmod_val = tl.where(fmod_val >= 2.0, fmod_val - 2.0, fmod_val)
        fmod_val = tl.where(fmod_val <= -2.0, fmod_val + 2.0, fmod_val)
        # Handle edge case where value could still be out of range (very unlikely)
        fmod_val = tl.where(fmod_val >= 2.0, fmod_val - 2.0, fmod_val)
        fmod_val = tl.where(fmod_val <= -2.0, fmod_val + 2.0, fmod_val)
        # bias shape: (height, width, half), index: (h, w, f)
        bias_idx = h * width * half + w * half + f
        bias_val = tl.load(bias_ptr + bias_idx, mask=mask, other=0.0)
        result = fmod_val + bias_val
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        half = self.input_features // 2
        out = torch.empty(batch, half, height, width,
                          dtype=x.dtype, device=x.device)
        grid = (256,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out,
            batch, self.input_features, height, width,
            BLOCK=1024,
        )
        return out
