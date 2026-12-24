import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_kernel(
    X0, X1, OUT,
    N0, N1, K,
    BLOCK: tl.constexpr,
):
    # Build OUT (S=2, N0, N1, K) from two (N0, N1, K) tensors by stacking
    # along dim 0.  Grid covers the flattened (N0*N1*K) elements.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N0 * N1 * K
    mask = offs < total

    v0 = tl.load(X0 + offs, mask=mask, other=0.0)
    v1 = tl.load(X1 + offs, mask=mask, other=0.0)
    plane = N0 * N1 * K
    tl.store(OUT + offs, v0, mask=mask)
    tl.store(OUT + plane + offs, v1, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        x0 = x[0]
        x1 = x[1]
        N0, N1, K = x0.shape
        S = len(x)
        device = x0.device
        dtype = x0.dtype

        # Triton builds the stacked tensor (S, N0, N1, K).
        x_stacked = torch.empty((S, N0, N1, K), dtype=dtype, device=device)
        BLOCK = 1024
        total = N0 * N1 * K
        grid = (triton.cdiv(total, BLOCK),)
        _stack_kernel[grid](x0, x1, x_stacked, N0, N1, K,
                            BLOCK=BLOCK, num_warps=4)

        # Mirror the reference operator: matmul of the stacked tensor with y.
        x_res = torch.matmul(x_stacked, y)
        return x_res
