import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigadd_scalar_kernel(X, P, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    # X, OUT are flattened 1D views of length n_elements.
    # P is a length-1 tensor (scalar broadcast over all of X).
    block_start = tl.program_id(0) * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    pv = tl.load(P)  # scalar
    y = tl.sigmoid(x) + pv
    tl.store(OUT + offs, y, mask=mask)


@triton.jit
def _sigadd_elem_kernel(X, P, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    # Elementwise: P has same flattened length as X.
    block_start = tl.program_id(0) * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    p = tl.load(P + offs, mask=mask)
    y = tl.sigmoid(x) + p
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

        if param_numel == 1:
            P1 = self.param.reshape(-1)  # length 1
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n_x, BLOCK_SIZE),)
            _sigadd_scalar_kernel[grid](xf, P1, out, n_x, BLOCK_SIZE=BLOCK_SIZE)
        elif param_numel == n_x:
            Pf = self.param.reshape(-1)
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n_x, BLOCK_SIZE),)
            _sigadd_elem_kernel[grid](xf, Pf, out, n_x, BLOCK_SIZE=BLOCK_SIZE)
        else:
            # Unexpected broadcast shape (reference always uses size-1 param, so not hit):
            # still compute sigmoid(x)+param in PyTorch to stay numerically correct.
            return torch.sigmoid(x) + self.param

        return out.reshape(x.shape)
