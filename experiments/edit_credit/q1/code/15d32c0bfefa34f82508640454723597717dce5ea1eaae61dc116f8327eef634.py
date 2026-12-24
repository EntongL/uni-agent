import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W1, W2, Out, N, BLOCK: tl.constexpr):
    x = tl.load(X + tl.arange(0, BLOCK))
    w1 = tl.load(W1 + tl.arange(0, BLOCK))
    w2 = tl.load(W2 + tl.arange(0, BLOCK))
    y = tl.where(x > 0, x, w1 * x)
    y = tl.where(y > 0, y, w2 * y)
    tl.store(Out + tl.arange(0, BLOCK), y)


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
