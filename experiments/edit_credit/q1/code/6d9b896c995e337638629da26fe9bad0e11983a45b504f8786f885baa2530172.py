import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel(x_ptr, out_ptr, R, C):
    """Cumulative product along dim 0 of a row-major tensor.

    The tensor is viewed as R leading rows, each of C flattened trailing
    elements (R * C == numel). Program col owns one trailing multi-index and
    walks the R rows for that index, accumulating the running product and
    storing each step. Row-major makes the R elements of one column exactly
    C apart in linear memory, so idx = r * C + col.
    """
    col = tl.program_id(0)
    acc = tl.full((), 1.0, dtype=x_ptr.dtype.element_ty)
    for r in tl.range(0, R):
        idx = r * C + col
        val = tl.load(x_ptr + idx)
        acc = acc * val
        tl.store(out_ptr + idx, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)

        numel = x.numel()
        ndim = x.dim()
        R = x.shape[0] if ndim >= 1 else 1
        C = numel // R

        _cumprod_dim0_kernel[(C,)](x, out, R, C)
        return out
