import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_bias_kernel(X, B, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    bias = tl.load(B + offs, mask=mask, other=0.0)
    y = tl.math.tanh(x) + bias
    tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fc = nn.Linear(in_features, out_features)
        self.tanh = nn.Tanh()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = self.out_features
        # softmax + linear computed in torch so the result is numerically
        # identical to the reference Model (same weights, same ops).
        s = F.softmax(x, dim=1)
        h = F.linear(s, self.fc.weight, self.fc.bias)
        out = torch.empty((M, K), dtype=torch.float32, device=x.device)
        _tanh_bias_kernel[(M,)](h, self.bias, out, K, BLOCK_N=K)
        return out
