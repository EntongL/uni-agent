import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # output shape: (16, 32, 32, 32) -> 524288 elements
    # linear index: b * 32768 + f2 * 1024 + h*32 + w
    b = offs // (32 * 32 * 32)
    rem = offs % (32 * 32 * 32)
    f2 = rem // (32 * 32)
    hw = rem % (32 * 32)
    h = hw // 32
    w = hw % 32
    # x shape: (16, 64, 32, 32)
    # a = x[b, f2, h, w], bval = x[b, f2+32, h, w]
    x_idx1 = (b * 64 + f2) * 32 * 32 + hw
    x_idx2 = (b * 64 + f2 + 32) * 32 * 32 + hw
    a = tl.load(x_ptr + x_idx1)
    bval = tl.load(x_ptr + x_idx2)
    # GLU: a * sigmoid(bval)
    sig = tl.exp(-bval) / (1.0 + tl.exp(-bval))
    y = a * sig
    # fmod(y, 2.0)
    y = y - 2.0 * tl.floor(y / 2.0)
    # bias shape: (32, 32, 32), index (h, w, f2)
    bias_idx = h * 32 * 32 + w * 32 + f2
    bv = tl.load(bias_ptr + bias_idx)
    tl.store(out_ptr + offs, y + bv)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], x.shape[1] // 2, x.shape[2], x.shape[3]),
                          device=x.device, dtype=x.dtype)
        n_elements = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _glu_fmod_bias_kernel[grid](x, self.bias, out, BLOCK=BLOCK)
        return out
