import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, Out, M, N, ClipValue, Dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements in input = M * N
    total = M * N
    # each program handles a tile of BLOCK elements from the input
    # we write the same clipped value into 3 slices of the output
    # output shape depends on Dim:
    #   Dim == 0: (3, M, N)
    #   Dim == 1: (M, 3, N)
    #   Dim == 2: (M, N, 3)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -ClipValue), ClipValue)
    if Dim == 0:
        # out[0][m][n], out[1][m][n], out[2][m][n] all same
        tl.store(Out + offs, x, mask=mask)
        tl.store(Out + total + offs, x, mask=mask)
        tl.store(Out + 2 * total + offs, x, mask=mask)
    elif Dim == 1:
        # out[m][0][n], out[m][1][n], out[m][2][n]
        # input index = m * N + n ; output base for slice s = m * (3*N) + s * N + n
        m = offs // N
        n = offs % N
        base = m * (3 * N) + n
        tl.store(Out + base, x, mask=mask)
        tl.store(Out + base + N, x, mask=mask)
        tl.store(Out + base + 2 * N, x, mask=mask)
    else:
        # out[m][n][0], out[m][n][1], out[m][n][2]
        # output index for slice s = (m * N + n) * 3 + s
        base = offs * 3
        tl.store(Out + base, x, mask=mask)
        tl.store(Out + base + 1, x, mask=mask)
        tl.store(Out + base + 2, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # flatten to 2D for indexing
        if x.dim() == 2:
            m, n = shape
        else:
            m = 1
            n = x.numel()
        out_shape = list(shape)
        out_shape.insert(self.stack_dimension, 3)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total = m * n
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _clip_stack_kernel[grid](
            x, out, m, n, self.clip_value, self.stack_dimension,
            BLOCK=BLOCK,
        )
        return out
