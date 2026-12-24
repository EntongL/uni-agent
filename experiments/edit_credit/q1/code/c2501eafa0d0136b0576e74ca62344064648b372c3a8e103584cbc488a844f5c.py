import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, N_INNER, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N_INNER
    x = tl.load(X + row * N_INNER + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    y = exp / denom
    out_row = row * (N_INNER + 1)
    tl.store(Out + out_row + offs, tl.zeros([BLOCK], dtype=Out.dtype.element_ty), mask=mask)
    single = tl.arange(0, 1)
    tl.store(Out + out_row + N_INNER + single, tl.reshape(y, [1]))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        shape = list(x.shape)
        n_inner = shape[self.dim]
        n_rows = 1
        for i in range(len(shape)):
            if i != self.dim:
                n_rows *= shape[i]
        out_shape = shape[:self.dim] + [1] + shape[self.dim:]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (n_rows,)
        _softmax_unsqueeze_kernel[grid](
            x, out, n_inner, BLOCK=BLOCK,
        )
        return out
