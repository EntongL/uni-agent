import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, half, width, in_features,
                          batch, BLOCK: tl.constexpr):
    n_out = batch * half * width * in_features
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_out
    # linear index over (batch, half, width, in_features)
    b = off // (half * width * in_features)
    rem = off % (half * width * in_features)
    i = rem // (width * in_features)
    rem2 = rem % (width * in_features)
    j = rem2 // in_features
    k = rem2 % in_features
    # x layout: (batch, 2*half, width, in_features)
    xidx = b * (2 * half * width * in_features) + i * width * in_features + j * in_features + k
    a = tl.load(x_ptr + xidx, mask=mask, other=0.0)
    bval = tl.load(x_ptr + xidx + half * width * in_features, mask=mask, other=0.0)
    glu = a * tl.sigmoid(bval)
    # fmod(glu, 2.0): truncation toward zero
    aglu = tl.abs(glu)
    f = aglu - 2.0 * tl.floor(aglu / 2.0)
    f = tl.where(glu < 0, -f, f)
    # bias layout: (half, width, in_features), broadcast over batch
    bidx = i * width * in_features + j * in_features + k
    bv = tl.load(bias_ptr + bidx, mask=mask, other=0.0)
    tl.store(out_ptr + off, f + bv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.input_features = input_features
        self.bias_shape = bias_shape

    def forward(self, x):
        batch = x.shape[0]
        half = x.shape[1] // 2
        width = x.shape[2]
        in_features = x.shape[3]
        out = torch.empty(batch, half, width, in_features,
                          device=x.device, dtype=x.dtype)
        n_out = batch * half * width * in_features
        BLOCK = 1024
        grid = (triton.cdiv(n_out, BLOCK),)
        _glu_fmod_bias_kernel[grid](x, self.bias, out, half, width, in_features,
                                    batch, BLOCK=BLOCK)
        return out
