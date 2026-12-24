import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(X, Out,
                              M, K,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K

    base = X + row * K
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)

    row_max = tl.max(x, 0)
    ex = tl.exp(x - row_max)
    row_sum = tl.sum(ex, 0)
    y = x - row_max - tl.log(row_sum)

    tl.store(Out + row * K + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        orig_shape = x.shape
        M = x.size(0)
        K = x.numel() // M
        x2d = x.view(M, K)

        out = torch.empty_like(x2d)

        BLOCK_SIZE = triton.next_power_of_2(K)
        _clamp_log_softmax_kernel[(M,)](
            x2d, out, M, K, BLOCK_SIZE=BLOCK_SIZE
        )
        return out.view(orig_shape)
