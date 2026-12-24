import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softplus_kernel(X, OUT,
                            n_rows, n_cols,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * n_cols

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask)

    # inclusive cumsum along the column axis
    cs = tl.cumsum(x, axis=0)

    # softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(cs))

    obase = OUT + row * n_cols
    tl.store(obase + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _cumsum_softplus_kernel[(n_rows,)](
            x, out,
            n_rows, n_cols,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
