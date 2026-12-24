import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_selu_kernel(x_ptr, out_ptr, in_features, out_features, BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * in_features
    out_row = out_ptr + row * out_features

    cols = tl.arange(0, BLOCK_IN)
    mask_in = cols < in_features
    x = tl.load(x_row + cols, mask=mask_in, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    softmax = exp / denom

    # SELU: scale * tanh(alpha * (x - threshold)) * (x > threshold) + scale * tanh(alpha) * (x <= threshold)
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    threshold = 0.0
    selu = scale * tl.math.tanh(alpha * (softmax - threshold)) * (softmax > threshold).to(tl.float32) + scale * tl.math.tanh(alpha) * (softmax <= threshold).to(tl.float32)

    out_cols = tl.arange(0, BLOCK_OUT)
    mask_out = out_cols < out_features
    tl.store(out_row + out_cols, selu, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), dtype=x.dtype, device=x.device)
        BLOCK_IN = triton.next_power_of_2(self.in_features)
        BLOCK_OUT = triton.next_power_of_2(self.out_features)
        _softmax_selu_kernel[(x.shape[0],)](
            x, out, self.in_features, self.out_features,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out
