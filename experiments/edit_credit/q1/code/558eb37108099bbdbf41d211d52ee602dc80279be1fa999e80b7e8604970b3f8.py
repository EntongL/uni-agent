import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_clamp_kernel(X, Y, K,
                       BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * K
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(base + offs, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    m = s / K
    m = tl.maximum(m, 0.0)
    m = tl.minimum(m, 1.0)
    tl.store(Y + row, m)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        K = x.shape[-1]
        x2 = x.reshape(-1, K)
        M = x2.shape[0]
        out2 = torch.empty((M,), device=x.device, dtype=x.dtype)

        BLOCK_K = triton.next_power_of_2(K)
        _mean_clamp_kernel[(M,)](x2, out2, K, BLOCK_K=BLOCK_K)

        return out2.reshape(x.shape[:-1])
