import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_kernel(x_ptr, vals_ptr, n_elem, k, BLOCK: tl.constexpr):
    # one program per row; n_elem elements, extract top-k values
    row = tl.program_id(0)
    base = x_ptr + row.to(tl.int64) * n_elem

    offs = tl.arange(0, BLOCK)
    mask = offs < n_elem

    # initial: valid elements -> their value, else -inf
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    valid = tl.where(mask, x != float("nan"), False)

    for kk in range(0, k):
        m = tl.max(tl.where(valid, x, float("-inf")))
        tl.store(vals_ptr + row * k + kk, m)
        # remove the selected element (all equal maxima)
        valid = valid & (x != m)


@triton.jit
def _reduce_kernel(vals_ptr, out_ptr, b, n_cols, k, BLOCK: tl.constexpr):
    # out[c] = sum over rows r of vals[r, c]
    c = tl.program_id(0)
    total = tl.zeros((BLOCK,), dtype=vals_ptr.dtype.element_ty)
    for r in range(0, b):
        offs = tl.arange(0, BLOCK)
        m = offs < n_cols
        v = tl.load(vals_ptr + r * n_cols + offs, mask=m, other=0.0)
        total += tl.where(offs == c, v, 0.0)
    tl.store(out_ptr + c, tl.sum(total))


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        n_elem = H * W
        n_cols = W
        k = self.k
        dev = x.device

        vals = torch.empty((B, n_cols, k), device=dev, dtype=x.dtype)
        out = torch.empty((n_cols, n_cols), device=dev, dtype=x.dtype)

        BLOCK = triton.next_power_of_2(max(n_elem, k, 1))
        _topk_kernel[(B,)](x, vals, n_elem, k, BLOCK=BLOCK)
        _reduce_kernel[(n_cols,)](vals, out, B, n_cols, k, BLOCK=triton.next_power_of_2(max(n_cols, 1)))
        return out
