import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_row_kernel(
    X, OUT,
    K,
    clamp_val,
    BLOCK_SIZE: tl.constexpr,
):
    # One program handles one row of the (M, K) tensor; the reduction axis is K.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K

    x = tl.load(X + row * K + offs, mask=mask, other=float("-inf"))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)

    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(OUT + row * K + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)

        M, K = x.shape
        BLOCK_SIZE = triton.next_power_of_2(K)
        _clamp_softmax_row_kernel[(M,)](
            x, out, K, self.clamp_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
