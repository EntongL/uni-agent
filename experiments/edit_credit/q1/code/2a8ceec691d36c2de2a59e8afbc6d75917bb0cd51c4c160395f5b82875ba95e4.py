import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_softmax_kernel(X, Out, in_features: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, in_features)
    x = tl.load(X + row * in_features + cols)
    mask = tl.isnan(x).to(tl.float32)
    # softmax over the mask row
    m = tl.max(mask, axis=0)
    exp = tl.exp(mask - m)
    out = exp / tl.sum(exp, axis=0)
    tl.store(Out + row * in_features + cols, out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        grid = (x.shape[0],)
        _isnan_softmax_kernel[grid](x, out, in_features=self.in_features)
        return out
