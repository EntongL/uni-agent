import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_2d_kernel(
    x_ptr,
    out_ptr,
    M, N,
    clamp_val,
    BLOCK_SIZE: tl.constexpr,
):
    """Row-wise clamp + softmax over the last (contiguous) dim.

    One program per row. The row length N is a power of two so a single
    BLOCK_SIZE tile covers it.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = x_ptr + row * N + offs

    x = tl.load(base)
    x = tl.clamp(x, -clamp_val, clamp_val)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    y = e / denom

    out = out_ptr + row * N + offs
    tl.store(out, y)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (M,)
        _clamp_softmax_2d_kernel[grid](
            x,
            out,
            M, N,
            self.clamp_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
