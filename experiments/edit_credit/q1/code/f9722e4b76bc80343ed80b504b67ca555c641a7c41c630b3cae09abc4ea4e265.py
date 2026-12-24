import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_exp(x):
    # explicit tanh via exp (avoids tl.math.tanh saturation on this platform)
    e = tl.exp(2.0 * x)
    return (e - 1.0) / (e + 1.0)


@triton.jit
def _softmax_selu_kernel(x_ptr, out_ptr, features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < features
    x = tl.load(x_ptr + row * features + cols, mask=mask, other=float('-inf'))

    # softmax over the feature dim: softmax_i = exp(x_i - max) / sum_j exp(x_j - max)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    softmax = e / tl.sum(e, axis=0)

    # selu with zero threshold: scale * tanh(alpha * x) for x > 0
    #                            scale * tanh(alpha)     for x <= 0
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    t = _tanh_exp(alpha * softmax)
    neg_const = scale * _tanh_exp(alpha)
    selu = scale * t * (softmax > 0).to(tl.float32) + neg_const * (softmax <= 0).to(tl.float32)

    tl.store(out_ptr + row * features + cols, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(self.in_features)
        _softmax_selu_kernel[(x.shape[0],)](
            x, out, self.in_features, BLOCK=BLOCK,
        )
        return out
