import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(X, Bias, Out, half_in_features, height, width, total_elems, BLOCK: tl.constexpr):
    # x shape: (batch, input_features, height, width)
    # input_features = 2 * half_in_features
    # glu(dim=1): left = x[:, :half, :, :], right = x[:, half:, :, :]
    # result shape (batch, height, width)
    # out = fmod(left * sigmoid(right), 2.0) + bias
    # bias shape: (height, width, half_in_features) -> broadcast to (batch, height, width)
    total = total_elems  # batch * height * width
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        b = offs // (height * width)
        rem = offs % (height * width)
        h = rem // width
        w = rem % width
        # x index for (b, f=0, h, w)
        x_base = b * (2 * half_in_features) * height * width
        left_idx = x_base + h * width + w
        right_idx = left_idx + half_in_features * height * width
        left = tl.load(X + left_idx, mask=mask, other=0.0)
        right = tl.load(X + right_idx, mask=mask, other=0.0)
        y = left * tl.sigmoid(right)
        y = y - tl.floor(y / 2.0) * 2.0
        bias_idx = h * width * half_in_features + w * half_in_features
        bias = tl.load(Bias + bias_idx, mask=mask, other=0.0)
        out = y + bias
        tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch = x.shape[0]
        half_in_features = self.input_features // 2
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty(batch, height, width, device=x.device, dtype=x.dtype)
        total_elems = batch * height * width
        BLOCK = 1024
        grid = (256,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out,
            half_in_features, height, width, total_elems,
            BLOCK=BLOCK,
        )
        return out
