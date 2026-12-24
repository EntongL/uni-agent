import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W1, W2, Out, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(X + off, mask=mask)
    # channel index within the channels dim (size C)
    c = (off // 4) % C
    a1 = tl.load(W1 + c, mask=mask, other=1.0)
    a2 = tl.load(W2 + c, mask=mask, other=1.0)
    y1 = tl.where(x > 0, x, a1 * x)
    y2 = tl.where(y1 > 0, y1, a2 * y1)
    tl.store(Out + off, y2, mask=mask)


@triton.jit
def _prelu_kernel2(X, W1, W2, Out, N, C, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(X + off, mask=mask)
    c = (off // 4) % C
    a1 = tl.load(W1 + c, mask=mask, other=1.0)
    a2 = tl.load(W2 + c, mask=mask, other=1.0)
    y1 = tl.where(x > 0, x, a1 * x)
    y2 = tl.where(y1 > 0, y1, a2 * y1)
    tl.store(Out + off, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        c = x.size(1)
        grid = (1,)
        _prelu_kernel2[grid](
            x, self.prelu1.weight, self.prelu2.weight, out, n, c,
            BLOCK=triton.next_power_of_2(n),
        )
        return out
