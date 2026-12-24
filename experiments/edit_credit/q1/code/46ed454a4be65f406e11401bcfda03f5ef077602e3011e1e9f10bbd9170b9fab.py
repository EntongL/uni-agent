import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_all_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    x = tl.load(x_ptr + row * in_features + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    positive = x > 0
    all_positive = tl.min(tl.where(positive, 1, 0), axis=0)
    result = tl.where(all_positive == 1, 1, 0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), dtype=torch.bool, device=x.device)
        BLOCK = 128
        grid = (x.shape[0],)
        _relu_all_kernel[grid](x, out, self.in_features, BLOCK=BLOCK)
        return out
