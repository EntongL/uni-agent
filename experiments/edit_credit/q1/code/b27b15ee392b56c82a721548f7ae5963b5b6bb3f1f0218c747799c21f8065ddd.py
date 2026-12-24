import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(
    x_ptr,
    out_ptr,
    K,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * K
    out_base = out_ptr + row * K

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K

    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)

    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    out = (x - x_max) - tl.log(denom)

    tl.store(out_base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M = x.size(0)
        K = x.numel() // M
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _clamp_log_softmax_kernel[(M,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return -out
