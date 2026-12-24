import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr,
    mean_ptr,
    out_ptr,
    n_inner,
    OUT_ROWS,
    BLOCK: tl.constexpr,
    I_BLOCK: tl.constexpr,
):
    # Each program handles one output row (a fixed position in the outer dims)
    # and reduces over the contiguous inner block of the flattened tensor.
    pid = tl.program_id(0)
    row = pid * BLOCK + tl.arange(0, BLOCK)
    row_mask = row < OUT_ROWS

    base = row * n_inner
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for i0 in range(0, n_inner, I_BLOCK):
        i = i0 + tl.arange(0, I_BLOCK)
        vals = tl.load(x_ptr + base[:, None] + i[None, :],
                       mask=row_mask[:, None], other=0.0)
        acc += tl.sum(vals, axis=1)
    m = tl.load(mean_ptr)
    out = acc / n_inner + m
    tl.store(out_ptr + row, out, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        flat = x.flatten()
        B, N = flat.shape
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        OUT_ROWS = B
        BLOCK = 16
        I_BLOCK = 1024
        grid = (triton.cdiv(OUT_ROWS, BLOCK),)
        _flatten_mean_kernel[grid](
            flat, self.mean, out,
            N, OUT_ROWS,
            BLOCK=BLOCK,
            I_BLOCK=I_BLOCK,
        )
        return out
