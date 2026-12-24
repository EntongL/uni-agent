import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softplus_kernel(X, OUT, in_features, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < in_features
    x = tl.load(X + row * in_features + offs, mask=mask)
    csum = tl.cumsum(x, axis=0)
    # Softplus: log(1 + exp(x)), beta=1, threshold=20
    sp = tl.where(csum > 20.0, csum, tl.log(1.0 + tl.exp(csum)))
    tl.store(OUT + row * in_features + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, K = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _cumsum_softplus_kernel[(B,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
