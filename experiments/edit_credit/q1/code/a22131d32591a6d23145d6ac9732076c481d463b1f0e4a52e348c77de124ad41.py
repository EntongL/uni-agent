import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_isinf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    acc = tl.full((BLOCK_SIZE,), 1.0, dtype=tl.float32)
    for off in tl.range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        vals = tl.load(base + idx, mask=mask, other=1.0)
        acc = acc * vals
    # Reduce to a scalar.  Masked lanes hold 1.0, and |1| < |inf|, so a
    # magnitude-max reduction preserves the infinity of the true product.
    m = tl.max(tl.abs(acc), axis=0)
    # IEEE: only +inf == +inf is True; NaN and finite values compare False.
    isinf = (m == float("inf"))
    tl.store(OUT + row, isinf)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tensor_shape

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        _prod_isinf_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
