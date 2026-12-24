import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log_softmax_kernel(x_ptr, out_ptr,
                             M, N,
                             BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    base = x_ptr + row * N + offs
    x = tl.load(base, mask=mask)

    # SiLU: x * sigmoid(x)
    sigmoid_x = tl.sigmoid(x)
    silu = x * sigmoid_x

    # log_softmax along dim 1
    x_max = tl.max(silu, axis=0, keep_dims=False)
    # masked max: set masked to -inf
    neg_mask = tl.where(mask, silu, float('-inf'))
    x_max = tl.max(neg_mask, axis=0)

    exp_x = tl.exp(silu - x_max)
    exp_sum = tl.sum(tl.where(mask, exp_x, 0.0), axis=0)
    log_sum = tl.log(exp_sum)

    result = silu - x_max - log_sum
    result = tl.where(mask, result, 0.0)

    tl.store(out_ptr + row * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _silu_log_softmax_kernel[(M,)](
            x, out, M, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
