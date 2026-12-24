import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(X, Bias, Out, half_features, height, width, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid // (height * width)
    rem = pid % (height * width)
    h = rem // width
    w = rem % width

    # output shape: (batch, height, width, half_features)
    out_base = ((batch * height + h) * width + w) * half_features

    offs = tl.arange(0, BLOCK)
    mask = offs < half_features

    # GLU(dim=1): input (batch, features, height, width)
    # first half: x[:, :half, h, w], second half: x[:, half:, h, w]
    in_base = (batch * 2 * half_features + h * width + w)
    a = tl.load(X + in_base + offs, mask=mask, other=0.0)
    b = tl.load(X + in_base + half_features + offs, mask=mask, other=0.0)

    y = a * tl.sigmoid(b)
    y = tl.fmod(y, 2.0)
    bias = tl.load(Bias + (h * width + w) * half_features + offs, mask=mask, other=0.0)
    y = y + bias

    tl.store(Out + out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.half_features = input_features // 2
        self.height = bias_shape[0]
        self.width = bias_shape[1]
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], self.height, self.width, self.half_features),
            device=x.device, dtype=x.dtype,
        )
        grid = (x.shape[0] * self.height * self.width,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out,
            self.half_features, self.height, self.width,
            BLOCK=triton.next_power_of_2(self.half_features),
        )
        return out
