import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, isin_ptr, out_ptr, N_ISIN,
                      BLOCK_X: tl.constexpr, BLOCK_ISIN: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    x_val = tl.load(x_ptr + row * N_ISIN + col)
    x_abs = tl.abs(x_val)
    # load isin set
    isin_val = tl.load(isin_ptr + tl.arange(0, BLOCK_ISIN))
    # compare
    match = tl.abs(x_abs - isin_val) < 1e-6
    result = tl.max(match.to(tl.int32))
    tl.store(out_ptr + row * N_ISIN + col, result.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N_ISIN = self.isin_input.shape[0]
        BLOCK_ISIN = triton.next_power_of_2(N_ISIN)
        grid = (x.shape[0], x.shape[1])
        _abs_isin_kernel[grid](
            x, self.isin_input, out, N_ISIN,
            BLOCK_X=1, BLOCK_ISIN=BLOCK_ISIN,
        )
        return out
