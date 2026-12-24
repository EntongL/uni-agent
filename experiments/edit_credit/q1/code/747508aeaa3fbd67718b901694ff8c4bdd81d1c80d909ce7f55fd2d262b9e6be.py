import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(
    X,                      # pointer to input tensor (contiguous, flat base)
    OUT,                    # pointer to output tensor (batch, dim1)
    flat_size,              # number of flattened columns per row
    dim1,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    base = row.to(tl.int64) * flat_size
    mask = offs < dim1

    # left operand:  x[:, :dim1]        -> flat offset base + offs
    # right operand: x[:, dim1:dim2]    -> flat offset base + dim1 + offs
    left = tl.load(X + base + offs, mask=mask, other=0.0)
    right = tl.load(X + base + dim1 + offs, mask=mask, other=0.0)

    # torch.logical_or(a, b) == (a != 0) | (b != 0).  This Triton/Ascend build
    # has no tl.logical_or, and its two-operand tl.max lowers to a reduce that
    # fails to compile.  Reproduce the !=0 semantics with pure elementwise ops:
    #   bit = ((a != 0) | (b != 0))  ->  1.0 / 0.0 in the input (float) dtype.
    # !=0, ==, invert and float casts are all elementwise and dtype-safe.
    lbit = (left != 0.0).to(tl.uint8)
    rbit = (right != 0.0).to(tl.uint8)
    orbit = (tl.invert(lbit) | tl.invert(rbit)).to(tl.uint8)   # ~a | ~b  (De Morgan)
    res = orbit.to(tl.float32)
    tl.store(OUT + row.to(tl.int64) * dim1 + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        flat = x.view(batch, -1)
        flat_size = flat.shape[1]
        dim1 = self.input_dim1
        out = torch.empty((batch, dim1), dtype=flat.dtype, device=flat.device)
        grid = (batch,)
        _flatten_logical_or_kernel[grid](
            flat, out, flat_size, dim1,
            BLOCK_SIZE=triton.next_power_of_2(dim1),
        )
        return out
