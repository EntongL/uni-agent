import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr,
    mean_ptr,
    out_ptr,
    N,            # size of the reduced dim
    OUT_ROWS,     # number of output rows
    x_stride_row, # stride (in elements) of one step in the flattened outer index
    x_stride_i,   # stride (in elements) between consecutive i of the reduced dim
    D,            # number of outer dims (<=4)
    BLOCK: tl.constexpr,
    I_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BLOCK + tl.arange(0, BLOCK)
    row_mask = row < OUT_ROWS

    # Reconstruct each row's input base offset from the multi-dim row index.
    r = row
    base = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for d in tl.static_range(0, 4):
        if d < D:
            base = base + (r % N) * x_stride_row
            r = r // N

    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for i0 in range(0, N, I_BLOCK):
        i = i0 + tl.arange(0, I_BLOCK)
        vals = tl.load(x_ptr + base[:, None] + i[None, :] * x_stride_i,
                       mask=row_mask[:, None], other=0.0)
        acc += tl.sum(vals, axis=1)

    m = tl.load(mean_ptr)
    out = acc / N + m
    tl.store(out_ptr + row, out, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = self.flatten(x).contiguous()
        shape = list(x.shape)
        mean_dim = self.mean_dim
        if mean_dim < 0:
            mean_dim += len(shape)
        N = shape[mean_dim]
        outer = shape[:mean_dim] + shape[mean_dim + 1:]
        OUT_ROWS = 1
        for s in outer:
            OUT_ROWS *= s

        out = torch.empty(outer, device=x.device, dtype=x.dtype)

        # Reduced-dim stride: product of dims after mean_dim.
        x_stride_i = 1
        for s in shape[mean_dim + 1:]:
            x_stride_i *= s
        # Flattened-outer row stride: product of dims before mean_dim.
        x_stride_row = 1
        for s in shape[:mean_dim]:
            x_stride_row *= s

        BLOCK = 16
        I_BLOCK = 1024
        grid = (triton.cdiv(OUT_ROWS, BLOCK),)
        _flatten_mean_kernel[grid](
            x, self.mean, out,
            N, OUT_ROWS,
            x_stride_row, x_stride_i, len(outer),
            BLOCK=BLOCK,
            I_BLOCK=I_BLOCK,
        )
        return out
