import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layernorm_kernel(X, W, B, Out, eps, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    base = X + row * N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(x)

    mean = tl.sum(s, axis=0) / N
    xc = tl.where(mask, s - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
    y = (s - mean) * rstd * w + b
    tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(normalized_shape))
        self.bias = nn.Parameter(torch.randn(normalized_shape))
        self.eps = eps
        self.N = int(torch.tensor(normalized_shape).prod())

    def forward(self, x):
        x = x.contiguous()
        N = self.N
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (x.numel() // N,)
        _sigmoid_layernorm_kernel[grid](
            x, self.weight, self.bias, out, self.eps, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
