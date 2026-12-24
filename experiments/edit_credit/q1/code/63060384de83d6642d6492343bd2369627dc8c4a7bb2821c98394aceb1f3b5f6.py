import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_selu_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x)
    exp_x = tl.exp(x - x_max)
    softmax_x = exp_x / tl.sum(exp_x)

    # SELU: scale * (x if x >= 0 else alpha * (exp(x) - 1))
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    selu = tl.where(softmax_x >= 0, softmax_x, alpha * (tl.exp(softmax_x) - 1))
    selu = scale * selu

    tl.store(out_ptr + row * n_cols + cols, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        n_cols = x.shape[1]
        out = torch.empty_like(x)
        BLOCK = 128
        grid = (x.shape[0],)
        _softmax_selu_kernel[grid](x, out, n_cols, BLOCK=BLOCK)
        return out
