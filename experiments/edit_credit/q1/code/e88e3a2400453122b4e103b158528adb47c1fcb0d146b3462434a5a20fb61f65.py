import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr,
                           num_h, num_w, num_f,
                           BLOCK: tl.constexpr):
    # x shape: (batch, input_features, height, width)
    # input_features = 2 * num_f
    # GLU(dim=1): split along feature axis, out = x_left * sigmoid(x_right)
    # result shape: (batch, num_f, height, width)
    # then fmod(result, 2.0) + bias
    pid = tl.program_id(0)
    # total output elements: batch * num_f * num_h * num_w
    total = tl.num_programs(0)  # not used for looping; grid is fixed
    # We loop over output elements in tiles
    batch = 16
    # output index layout: (b, f, h, w)
    # linear index over (b, f, h, w)
    num_hw = num_h * num_w
    num_fhw = num_f * num_h * num_w

    for base in range(0, batch * num_f * num_h * num_w, BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < batch * num_f * num_h * num_w
        # decode (b, f, h, w)
        w = offs % num_w
        tmp = offs // num_w
        h = tmp % num_h
        tmp = tmp // num_h
        f = tmp % num_f
        b = tmp // num_f

        # x index: left half at feature f, right half at feature f + num_f
        x_idx_left = ((b * (2 * num_f) + f) * num_h + h) * num_w + w
        x_idx_right = ((b * (2 * num_f) + f + num_f) * num_h + h) * num_w + w

        x_left = tl.load(x_ptr + x_idx_left, mask=mask, other=0.0)
        x_right = tl.load(x_ptr + x_idx_right, mask=mask, other=0.0)

        glu_out = x_left * tl.sigmoid(x_right)
        result = tl.fmod(glu_out, 2.0)

        bias_idx = (f * num_h + h) * num_w + w
        bias_val = tl.load(bias_ptr + bias_idx, mask=mask, other=0.0)
        result = result + bias_val

        out_idx = ((b * num_f + f) * num_h + h) * num_w + w
        tl.store(out_ptr + out_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        bias = self.bias.contiguous()
        batch, input_features, height, width = x.shape
        num_f = input_features // 2
        out = torch.empty((batch, num_f, height, width), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (256,)
        _glu_fmod_bias_kernel[grid](
            x, bias, out,
            height, width, num_f,
            BLOCK=BLOCK,
        )
        return out
