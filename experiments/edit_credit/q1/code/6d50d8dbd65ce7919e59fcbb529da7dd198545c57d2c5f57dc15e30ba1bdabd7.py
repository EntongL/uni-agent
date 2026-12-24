import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(
    x_ptr, out_ptr, n,
    BLOCK: tl.constexpr,
):
    # out is [n*n, 2]; out[(i*n+j)*2 + 0] = tanh(x[i])
    # out[(i*n+j)*2 + 1] = tanh(x[j])
    # Each program handles one output row (i*n + j) over a block of such rows.
    pid = tl.program_id(0)
    row = pid * BLOCK + tl.arange(0, BLOCK)
    mask = row < (n * n)
    i = row // n
    j = row % n
    xi = tl.load(x_ptr + i, mask=mask, other=0.0)
    xj = tl.load(x_ptr + j, mask=mask, other=0.0)
    ti = tl.math.tanh(xi)
    tj = tl.math.tanh(xj)
    out_idx = row * 2
    tl.store(out_ptr + out_idx, ti, mask=mask)
    tl.store(out_ptr + out_idx + 1, tj, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.tanh = nn.Tanh()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty((n * n, 2), device=x.device, dtype=x.dtype)
        BLOCK = 64
        grid = (triton.cdiv(n * n, BLOCK),)
        _meshgrid_stack_tanh_kernel[grid](
            x, out, n,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
