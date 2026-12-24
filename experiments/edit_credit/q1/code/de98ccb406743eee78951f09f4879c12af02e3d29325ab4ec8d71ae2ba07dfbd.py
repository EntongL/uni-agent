import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, DIM_SIZE, OUTER, INNER,
                               DIM_OUTER, DIM_INNER, BLOCK: tl.constexpr):
    # Softmax along axis `dim`. We flatten the tensor into (rows, cols) where
    # each program handles one "column" (a fixed set of non-dim indices) and
    # reduces over the dim axis (DIM_SIZE elements).
    #
    # Memory layout of X (row-major over original shape):
    #   For a given non-dim index combination, the dim axis may be either the
    #   outer or inner flattened axis depending on whether dim is the last axis.
    col = tl.program_id(0)
    # col indexes over OUTER*INNER non-dim positions.
    offs = tl.arange(0, BLOCK)
    mask = offs < DIM_SIZE
    if DIM_OUTER:
        # dim axis is the outer flattened axis: element (d, col) at d*INNER + col
        ptrs = offs * INNER + col
    else:
        # dim axis is the inner flattened axis: element (col, d) at col*DIM_SIZE + d
        ptrs = col * DIM_SIZE + offs
    x = tl.load(X + ptrs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    y = exp / denom
    tl.store(Out + ptrs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        shape = list(x.shape)
        ndim = len(shape)
        dim_size = shape[self.dim]
        # dim axis is "outer" (strided) if it is not the last axis
        dim_outer = self.dim != ndim - 1
        inner = 1
        for i in range(self.dim + 1, ndim):
            inner *= shape[i]
        outer = 1
        for i in range(0, self.dim):
            outer *= shape[i]
        n_cols = outer * inner
        out_shape = shape[:self.dim] + [1] + shape[self.dim:]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (n_cols,)
        _softmax_unsqueeze_kernel[grid](
            x, out, dim_size, outer, inner, dim_outer, 0, BLOCK=BLOCK,
        )
        return out
