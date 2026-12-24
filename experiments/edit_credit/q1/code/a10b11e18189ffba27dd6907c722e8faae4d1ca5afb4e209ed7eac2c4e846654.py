import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_kernel(x_ptr, out_ptr, N, dim, BLOCK_N: tl.constexpr, K: tl.constexpr):
    # x shape: [outer, N] where the reduction dim is the last axis of size N.
    # Each program handles one row (one outer index).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    # softmax along this row
    vmax = tl.max(vals, 0)
    exp = tl.exp(vals - vmax)
    exp = tl.where(mask, exp, 0)
    denom = tl.sum(exp, 0)
    sm = exp / denom
    # topk along the row, k=K (K=2). Produce top-K values in descending order.
    # Iterate: repeatedly find max, write it, mask it out.
    work = tl.where(mask, sm, float('-inf'))
    for i in tl.range(K):
        m = tl.max(work, 0)
        idx = tl.argmax(work, 0)
        tl.store(out_ptr + row * K + i, m)
        work = tl.where(offs == idx, float('-inf'), work)


def _run(x, dim):
    # Move reduction dim to last.
    x_in = x
    ndim = x_in.ndim
    N = x_in.shape[dim]
    outer = x_in.numel() // N
    # permute so dim is last
    if dim != ndim - 1:
        perm = list(range(ndim))
        perm[dim] = ndim - 1
        perm[ndim - 1] = dim
        x_flat = x_in.permute(perm).reshape(outer, N).contiguous()
    else:
        x_flat = x_in.reshape(outer, N).contiguous()
    K = 2
    out = torch.empty((outer, K), dtype=x_flat.dtype, device=x_flat.device)
    BLOCK_N = triton.next_power_of_2(N)
    _softmax_topk_kernel[(outer,)](x_flat, out, N, dim, BLOCK_N=BLOCK_N, K=K)
    top2 = out.reshape(outer, K)
    # topk returns values sorted descending along the reduced dim.
    # Reconstruct output shape: replace dim with K.
    if dim != ndim - 1:
        inv_perm = list(range(ndim))
        inv_perm[dim] = ndim - 1
        inv_perm[ndim - 1] = dim
        # out has shape [outer, K] where last axis is the topk result.
        # We need to put K at position `dim` in the original layout.
        # Original shape with dim replaced by K:
        orig_shape = list(x_in.shape)
        orig_shape[dim] = K
        # Build the result: reshape out to match, then permute back.
        # out is [outer_rows, K]. outer_rows corresponds to the product of all
        # other dims. We need to figure out the shape of the "outer" part.
        # Since we permuted dim to last, the outer part is the remaining dims
        # in their permuted order.
        outer_shape = list(x_in.shape)
        outer_shape.pop(dim)
        result = top2.reshape(outer_shape + [K])
        # Now permute back: we need K at position `dim`.
        # result has shape outer_shape + [K]; the K axis is at position len(outer_shape) = ndim-1.
        # We want it at position `dim`.
        if dim != ndim - 1:
            # build perm to move last axis to position dim
            perm_back = list(range(ndim))
            perm_back[dim] = ndim - 1
            perm_back[ndim - 1] = dim
            result = result.permute(perm_back).contiguous()
        return result
    else:
        orig_shape = list(x_in.shape)
        orig_shape[dim] = K
        return top2.reshape(orig_shape)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return _run(x, self.dim)
