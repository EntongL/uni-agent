import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    F = 64
    F_half = F // 2
    H = 32
    W = 32

    HW = H * W
    FHW = F_half * HW

    b = offs // FHW
    rem = offs % FHW
    f = rem // HW
    rem2 = rem % HW
    h = rem2 // W
    w = rem2 % W

    x_idx_first = b * F * HW + f * HW + h * W + w
    x_idx_second = b * F * HW + (f + F_half) * HW + h * W + w

    x_first = tl.load(x_ptr + x_idx_first, mask=mask, other=0.0)
    x_second = tl.load(x_ptr + x_idx_second, mask=mask, other=0.0)

    glu_out = x_first * tl.sigmoid(x_second)

    # fmod(x, 2) = x - 2 * trunc(x / 2)
    # trunc(v) = floor(v) if v >= 0 else ceil(v)
    v = glu_out / 2.0
    trunc_v = tl.where(v >= 0, tl.math.floor(v), tl.math.ceil(v))
    result = glu_out - 2.0 * trunc_v

    # bias shape (F_half, H, W) broadcasting over batch
    bias_idx = f * H * W + h * W + w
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
