import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(
    x_ptr, out_ptr,
    M, N,
    clamp_val,
    BLOCK_SIZE: tl.constexpr,
):
    # Softmax along dim=1 for a 2D tensor of shape (M, N).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    base = x_ptr + row * N + offs
    x = tl.load(base, mask=mask, other=float("-inf"))

    # clamp to [-clamp_val, clamp_val]
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)

    # softmax
    x_max = tl.max(x, axis=0)
    x_max = tl.where(tl.isinf(x_max), 0.0, x_max)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    out = exp_x / denom

    out_base = out_ptr + row * N + offs
    tl.store(out_base, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        if x.dim() == 2:
            M, N = x.shape
        else:
            M, N = x.shape[0], x.numel() // x.shape[0]

        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (M,)
        _clamp_softmax_kernel[grid](
            x, out,
            M, N,
            self.clamp_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
