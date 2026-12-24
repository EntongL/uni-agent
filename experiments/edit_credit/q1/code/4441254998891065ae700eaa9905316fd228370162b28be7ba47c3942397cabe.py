import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigadd_kernel(X, P, OUT, n_elements, param_scalar, BLOCK_SIZE: tl.constexpr):
    # X, OUT are flattened 1D views of length n_elements.
    # When param_scalar != 0, P is a length-1 tensor broadcast over all of X.
    # Otherwise P has the same flattened length as X and is added elementwise.
    block_start = tl.program_id(0) * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    if param_scalar != 0:
        pv = tl.load(P)                       # scalar broadcast
        y = tl.sigmoid(x) + pv
    else:
        pv = tl.load(P + offs, mask=mask)     # elementwise
        y = tl.sigmoid(x) + pv
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_size):
        super().__init__()
        # parameter_size is a torch.Size (e.g. [1]); build param to match reference exactly.
        ps = tuple(int(s) for s in parameter_size)
        self.param = nn.Parameter(torch.randn(ps))

    def forward(self, x):
        xf = x.reshape(-1)
        n_x = xf.numel()
        out = torch.empty_like(xf)

        param_numel = self.param.numel()
        # Reference always yields a size-1 param (scalar broadcast). Fall back to an
        # elementwise read only if param happens to match x's element count.
        if param_numel == 1:
            Parg = self.param.reshape(-1)
            scalar_flag = 1
        else:
            Parg = self.param.reshape(-1)
            scalar_flag = 0

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_x, BLOCK_SIZE),)
        _sigadd_kernel[grid](xf, Parg, out, n_x, scalar_flag, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
