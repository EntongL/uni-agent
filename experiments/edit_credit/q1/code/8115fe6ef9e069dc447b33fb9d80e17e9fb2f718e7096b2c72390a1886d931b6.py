import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, isin_ptr, out_ptr, N_ISIN, x_numel, BLOCK_X: tl.constexpr, BLOCK_I: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles a tile of x elements
    x_off = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = x_off < x_numel
    x_vals = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)
    x_abs = tl.abs(x_vals)
    # check if any isin value matches
    found = tl.zeros([BLOCK_X], dtype=tl.int32)
    for i_start in range(0, N_ISIN, BLOCK_I):
        i_off = i_start + tl.arange(0, BLOCK_I)
        i_mask = i_off < N_ISIN
        i_vals = tl.load(isin_ptr + i_off, mask=i_mask, other=0.0)
        # compare x_abs (BLOCK_X,1) with i_vals (1,BLOCK_I)
        match = (x_abs[:, None] == i_vals[None, :])
        found += tl.max(tl.max(match.to(tl.int32), axis=1), axis=0)
    result = (found > 0).to(tl.int32)
    tl.store(out_ptr + x_off, result, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        n_isin = self.isin_input.numel()
        x_numel = x.numel()
        BLOCK_X = 128
        BLOCK_I = 128
        grid = (triton.cdiv(x_numel, BLOCK_X),)
        _abs_isin_kernel[grid](
            x, self.isin_input, out, n_isin, x_numel,
            BLOCK_X=BLOCK_X, BLOCK_I=BLOCK_I,
        )
        return out
