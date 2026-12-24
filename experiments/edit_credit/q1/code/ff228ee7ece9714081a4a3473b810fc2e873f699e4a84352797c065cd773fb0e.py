import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_twice_kernel(X, W1, W2, OUT,
                         C, N,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    x = tl.load(X + offs, mask=mask)
    c = (offs % C).to(tl.int32)
    w1 = tl.load(W1 + c, mask=mask)
    w2 = tl.load(W2 + c, mask=mask)

    y1 = tl.where(x > 0, x, x * w1)
    y2 = tl.where(y1 > 0, y1, y1 * w2)

    tl.store(OUT + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        C = x.size(1)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _prelu_twice_kernel[grid](
            x, self.prelu1.weight, self.prelu2.weight, out,
            C, N,
            BLOCK=BLOCK,
        )
        return out
