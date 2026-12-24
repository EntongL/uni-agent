import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, DIM_SIZE, INNER, DIM_OUTER, BLOCK: tl.constexpr):
    # Softmax along axis `dim`. Each program handles one "column" (a fixed set
    # of non-dim indices) and reduces over the dim axis (DIM_SIZE elements).
    col = tl.program_id(0)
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
        shape = torch.tensor(x.shape, dtype=torch.int64)
        ndim = x.dim()
        dim_size = x.shape[self.dim]
        dim_outer = self.dim != ndim - 1
        inner = torch.prod(shape[self.dim + 1:]).item() if self.dim + 1 < ndim else 1
        outer = torch.prod(shape[:self.dim]).item() if self.dim > 0 else 1
        n_cols = outer * inner
        out_shape = list(x.shape[:self.dim]) + [1] + list(x.shape[self.dim:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (n_cols,)
        _softmax_unsqueeze_kernel[grid](
            x, out, dim_size, inner, dim_outer, BLOCK=BLOCK,
        )
        return out
