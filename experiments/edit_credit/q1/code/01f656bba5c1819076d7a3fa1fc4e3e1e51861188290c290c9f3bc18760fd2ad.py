import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(x_ptr, out_ptr, in_features, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < in_features
    x = tl.load(x_ptr + row * in_features + cols, mask=mask, other=0.0)
    isnan = tl.isnan(x)
    mask_f = isnan.to(tl.float32)
    # softmax over the row of the boolean (float) vector
    m = tl.max(mask_f, axis=0)
    exp = tl.exp(mask_f - m)
    denom = tl.sum(exp, axis=0)
    result = exp / denom
    tl.store(out_ptr + row * in_features + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(self.in_features)
        grid = (x.shape[0],)
        _isnan_softmax_kernel[grid](x, out, self.in_features, BLOCK_N=BLOCK_N)
        return out
