import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(
    x_ptr,
    out_ptr,
    n,
    cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    k = offs
    mask = offs < n

    xflat = k * cols + k
    val = tl.load(x_ptr + xflat, mask=mask, other=0.0)
    isneg = tl.where(val == float("-inf"), 1.0, 0.0)
    tl.store(out_ptr + offs, isneg, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.tensor = nn.Parameter(torch.full(tensor_shape, float("-inf")))

    def forward(self, x):
        if x.dim() == 1:
            n = x.numel()
            cols = 1
        else:
            rows = x.shape[0]
            cols = x.shape[1]
            if rows < cols:
                n = rows
            else:
                n = cols
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _isneginf_diag_kernel[grid](x, out, n, cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
