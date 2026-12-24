import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(X_ptr, Y_ptr, M,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * M
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    x = tl.load(X_ptr + base + offs, mask=mask, other=float("-inf"))
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)

    m = tl.max(x, 0)
    e = tl.exp(x - m)
    lse = tl.sum(e, 0)
    out = (x - m) - tl.log(lse)

    tl.store(Y_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        orig_shape = x.shape
        x = x.view(x.size(0), -1)
        B, M = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(M)
        _clamp_log_softmax_kernel[(B,)](x, y, M, BLOCK_SIZE=BLOCK_SIZE)

        return y.view(orig_shape)
