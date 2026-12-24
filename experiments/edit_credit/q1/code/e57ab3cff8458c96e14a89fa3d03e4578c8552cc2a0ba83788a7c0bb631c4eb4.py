import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, g0_ptr, g1_ptr, out_ptr,
                     n_rows, n_cols,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    mask = tl.arange(0, BLOCK_SIZE) < n_cols
    x = tl.load(base + mask, other=0.0, mask=mask)
    # torch.any over the row: true if any element is nonzero.
    # Use max over 0/1 flags (exact for 0/1 values) instead of a wide sum.
    any_val = tl.max((x != 0.0).to(tl.int32), axis=0)
    # The reference computes gelu(any + bias); with any in {0,1} the result is
    # one of two host-precomputed scalars (computed in fp64 to match the
    # fp64 golden), so select between them with a trivial tl.where.
    g0 = tl.load(g0_ptr)
    g1 = tl.load(g1_ptr)
    out = tl.where(any_val == 1, g1, g0)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        # Precompute gelu(any + bias) for any in {0,1} in fp64 to match the
        # fp64 reference, then cast to the output dtype.
        with torch.no_grad():
            b64 = self.bias.to(torch.float64)
            g0 = self.gelu(b64).to(x.dtype)
            g1 = self.gelu(b64 + 1.0).to(x.dtype)
        out = torch.empty((n_rows, 1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(1, n_cols))
        _any_gelu_kernel[(n_rows,)](
            x, g0, g1, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
