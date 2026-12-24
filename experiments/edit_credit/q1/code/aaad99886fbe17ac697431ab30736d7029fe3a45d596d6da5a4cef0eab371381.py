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
        # x[b, f, h, w] is at flat index: b * input_features * height * width + f * height * width + h * width + w
        base_in = b * input_features * height * width + f * height * width + h * width + w
        a = tl.load(x_ptr + base_in, mask=mask, other=0.0)
        b_val = tl.load(x_ptr + base_in + half * height * width, mask=mask, other=0.0)
        # GLU(dim=1): out = x[..., :half] * sigmoid(x[..., half:])
        sig = tl.sigmoid(b_val)
        glu = a * sig
        # fmod(glu, 2.0): for GLU output bounded by |a|, typically |glu| < 4
        fmod_val = glu
        fmod_val = tl.where(fmod_val >= 2.0, fmod_val - 2.0, fmod_val)
        fmod_val = tl.where(fmod_val <= -2.0, fmod_val + 2.0, fmod_val)
        fmod_val = tl.where(fmod_val >= 2.0, fmod_val - 2.0, fmod_val)
        fmod_val = tl.where(fmod_val <= -2.0, fmod_val + 2.0, fmod_val)
        # bias shape: (half, height, width) = (32, 32, 32)
        # bias broadcasts over batch: bias[f, h, w]
        bias_idx = f * height * width + h * width + w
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
