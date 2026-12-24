import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, isin_ptr, out_ptr, N_ISIN,
                      x_rows, x_cols,
                      BLOCK_X: tl.constexpr, BLOCK_ISIN: tl.constexpr):
    row = tl.program_id(0)
    col_off = tl.program_id(1) * BLOCK_X
    cols = col_off + tl.arange(0, BLOCK_X)
    col_mask = cols < x_cols
    x_vals = tl.load(x_ptr + row * x_cols + cols, mask=col_mask, other=0.0)
    x_vals = tl.abs(x_vals)
    # isin: for each x_val, check if any isin element equals it
    result = tl.zeros([BLOCK_X], dtype=tl.int32)
    isin_off = 0
    while isin_off < N_ISIN:
        isin_cols = isin_off + tl.arange(0, BLOCK_ISIN)
        isin_mask = isin_cols < N_ISIN
        isin_vals = tl.load(isin_ptr + isin_cols, mask=isin_mask, other=0.0)
        # compare x_vals [BLOCK_X] vs isin_vals [BLOCK_ISIN]
        match = (x_vals[:, None] == isin_vals[None, :])
        result += tl.max(tl.where(isin_mask[None, :], match, 0).to(tl.int32), axis=1)
        isin_off += BLOCK_ISIN
    out = (result > 0).to(tl.int8)
    tl.store(out_ptr + row * x_cols + cols, out, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x_rows, x_cols = x.shape
        isin = self.isin_input
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        BLOCK_X = 128
        BLOCK_ISIN = 128
        grid = (x_rows, tl.cdiv(x_cols, BLOCK_X))
        _abs_isin_kernel[grid](
            x, isin, out, isin.shape[0],
            x_rows, x_cols,
            BLOCK_X=BLOCK_X, BLOCK_ISIN=BLOCK_ISIN,
        )
        return out
