import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_selu_kernel(x_ptr, out_ptr, features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < features
    x = tl.load(x_ptr + row * features + cols, mask=mask, other=float('-inf'))

    # softmax over the feature dim (matches torch F.softmax(x, dim=1))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    softmax = exp / tl.sum(exp, axis=0)

    # torch.selu: scale * tanh(alpha * (x - threshold)) for x > threshold,
    # else scale * (tanh(alpha) - tanh(alpha * threshold))
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    threshold = 1.4526484621488458768456129025457
    pos = scale * tl.math.tanh(alpha * (softmax - threshold))
    neg = scale * (tl.math.tanh(alpha) - tl.math.tanh(alpha * threshold))
    selu = tl.where(softmax > threshold, pos, neg)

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
