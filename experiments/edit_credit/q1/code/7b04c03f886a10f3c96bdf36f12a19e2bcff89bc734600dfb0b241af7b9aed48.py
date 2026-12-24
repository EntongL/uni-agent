import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(x_ptr, out_ptr,
                          in_features,
                          BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < in_features
    x = tl.load(x_ptr + row * in_features + offs, mask=mask)
    x = x.to(tl.float32)
    is_nan = tl.math.isnan(x)
    v = tl.where(is_nan, 1.0, 0.0)
    m = tl.max(v, axis=0)
    s = tl.sum(v, axis=0)
    y = tl.where(m > 0, s, 1.0)
    res = v / y
    res = tl.where(mask, res, 0.0)
    tl.store(out_ptr + row * in_features + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        in_features = self.in_features
        BLOCK_N = triton.next_power_of_2(in_features)
        _isnan_softmax_kernel[(x.shape[0],)](
            x, out, in_features, BLOCK_N=BLOCK_N
        )
        return out
