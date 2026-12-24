import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    X_ptr,
    Out_ptr,
    N0,
    N1,
    clip_value,
    BLOCK_SIZE: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    # 2D input x of shape (N0, N1); clip and replicate into 3 copies.
    # S0/S1/S2 give the output shape along the three dims after stacking.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    n_inner = S1 * S2

    i = offs // n_inner
    j = offs % n_inner
    row = i // S2
    col = i % S2

    xmask = (row < N0) & (col < N1)
    x = tl.load(X_ptr + row * N1 + col, mask=xmask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)

    # broadcast over the 3 stack copies
    vals = tl.broadcast_to(x[:, None], (BLOCK_SIZE, 3))
    out_ptrs = Out_ptr + offs[:, None] + 3 * n_inner * tl.arange(0, 3)[None, :]
    tl.store(out_ptrs, vals, mask=xmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x, clip_value=None):
        if clip_value is None:
            clip_value = self.clip_value
        clip_value = float(clip_value)
        d = self.stack_dimension
        N0, N1 = x.shape
        if d == 0:
            shape = (3, N0, N1)
        elif d == 1:
            shape = (N0, 3, N1)
        else:
            shape = (N0, N1, 3)

        out = torch.empty(shape, device=x.device, dtype=x.dtype)
        S0, S1, S2 = shape
        total = S0 * S1 * S2
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clip_stack_kernel[grid](
            x, out, N0, N1, clip_value,
            BLOCK_SIZE=BLOCK_SIZE, S0=S0, S1=S1, S2=S2,
        )
        return out
