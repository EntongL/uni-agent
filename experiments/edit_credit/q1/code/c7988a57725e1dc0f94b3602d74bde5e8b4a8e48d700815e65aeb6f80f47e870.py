import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # x shape: (batch, input_features, height, width)
    # GLU(dim=1): split along axis 1 (input_features)
    # first half: x[:, :F//2, :, :], second half: x[:, F//2:, :, :]
    # output shape: (batch, F//2, height, width)
    # bias shape: (height//2? no, (2*height//2, width, F//2) = (height, width, F//2))
    # Actually bias_shape = (2*height//2, width, input_features//2) = (height, width, F//2)
    # Wait: 2*height//2 = height = 32. So bias is (32, 32, 32) = (height, width, F//2)
    # But output of GLU is (batch, F//2, height, width) = (16, 32, 32, 32)
    # bias is (32, 32, 32) which broadcasts over batch
    # bias dims: (height, width, F//2) but output is (batch, F//2, height, width)
    # So bias[i,j,k] where i=height, j=width, k=F//2
    # output[b, f, h, w] = fmod(x[b, f, h, w] * x[b, f+F//2, h, w], 2.0) + bias[h, w, f]
    # Let's flatten: total output elements = batch * (F//2) * height * width
    # For output index n: b = n // ((F//2)*height*width), rem = n % ((F//2)*height*width)
    # f = rem // (height*width), rem2 = rem % (height*width)
    # h = rem2 // width, w = rem2 % width
    # x_first = x[b, f, h, w], x_second = x[b, f + F//2, h, w]
    # bias = bias[h, w, f]
    F = 64  # input_features
    F_half = F // 2
    H = 32
    W = 32
    batch = 16

    HW = H * W
    FHW = F_half * HW

    b = offs // FHW
    rem = offs % FHW
    f = rem // HW
    rem2 = rem % HW
    h = rem2 // W
    w = rem2 % W

    # x index: b * F * HW + feat * HW + h * W + w
    x_idx_first = b * F * HW + f * HW + h * W + w
    x_idx_second = b * F * HW + (f + F_half) * HW + h * W + w

    x_first = tl.load(x_ptr + x_idx_first, mask=mask, other=0.0)
    x_second = tl.load(x_ptr + x_idx_second, mask=mask, other=0.0)

    # GLU: first * sigmoid(second)
    glu_out = x_first * tl.sigmoid(x_second)

    # fmod
    result = tl.fmod(glu_out, 2.0)

    # bias index: h * (W * F_half) + w * F_half + f
    bias_idx = h * W * F_half + w * F_half + f
    bias_val = tl.load(bias_ptr + bias_idx, mask=mask, other=0.0)

    result = result + bias_val

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[1] // 2, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
        N = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _glu_fmod_bias_kernel[grid](x, self.bias, out, N, BLOCK=BLOCK)
        return out
