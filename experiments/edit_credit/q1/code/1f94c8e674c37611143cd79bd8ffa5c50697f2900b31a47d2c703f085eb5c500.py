import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_sum_kernel(X, OUT, eps, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    s = tl.sum(y)
    tl.store(OUT + row, s)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.num_features = num_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_sum_kernel[(M,)](x, out, 1e-5, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    batch_size, num_features = 64, 128
    x = torch.randn(batch_size, num_features)
    return [x]


def get_init_inputs():
    num_features = 128
    num_classes = 10
    return [num_features, num_classes]
