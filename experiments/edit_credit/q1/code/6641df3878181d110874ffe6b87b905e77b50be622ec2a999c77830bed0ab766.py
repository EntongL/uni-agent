import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_selu_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1)
    offset = cols * BLOCK
    idx = offset + tl.arange(0, BLOCK)
    mask = idx < n_cols
    x = tl.load(x_ptr + row * n_cols + idx, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp = tl.where(mask, exp, 0.0)
    total = tl.sum(exp, axis=0)
    y = exp / total
    # SELU
    alpha = 1.6732632423543772
    scale = 1.0507009873554805
    y = tl.where(y > 0, scale * y, alpha * tl.exp(y) - alpha)
    tl.store(out_ptr + row * n_cols + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_cols = x.shape[1]
        BLOCK = 128
        grid = (x.shape[0], triton.cdiv(n_cols, BLOCK))
        _softmax_selu_kernel[grid](x, out, n_cols, BLOCK=BLOCK)
        return out
