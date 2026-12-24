import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, isin_ptr, out_ptr, N, BLOCK_X: tl.constexpr, BLOCK_ISIN: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(x_ptr + row * N + tl.arange(0, BLOCK_X))
    x = tl.abs(x)
    found = tl.zeros([BLOCK_X], dtype=tl.int32)
    for off in range(0, N, BLOCK_ISIN):
        vals = tl.load(isin_ptr + off + tl.arange(0, BLOCK_ISIN))
        match = (x[:, None] == vals[None, :]).to(tl.int32)
        found = found | tl.max(match, axis=1)
    tl.store(out_ptr + row * N + tl.arange(0, BLOCK_X), found.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK_X = 128
        BLOCK_ISIN = 128
        grid = (x.shape[0],)
        _abs_isin_kernel[grid](x, self.isin_input, out, N,
                               BLOCK_X=BLOCK_X, BLOCK_ISIN=BLOCK_ISIN)
        return out
