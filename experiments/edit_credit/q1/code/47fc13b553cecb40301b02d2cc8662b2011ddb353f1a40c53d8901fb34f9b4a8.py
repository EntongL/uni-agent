import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W1, W2, Out, N, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    x = tl.load(X + idx)
    w1 = tl.load(W1 + 0)
    w2 = tl.load(W2 + 0)
    y = tl.maximum(x, 0.0) + w1 * tl.minimum(x, 0.0)
    y = tl.maximum(y, 0.0) + w2 * tl.minimum(y, 0.0)
    tl.store(Out + idx, y)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        block = max(16, triton.next_power_of_2(numel))
        _prelu_kernel[(1,)](
            x, self.prelu1.weight, self.prelu2.weight, out,
            numel, BLOCK=block,
        )
        return out
