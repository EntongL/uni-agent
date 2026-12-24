import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, isin_ptr, out_ptr, N, BLOCK_X: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(x_ptr + row * N + tl.arange(0, BLOCK_X))
    x = tl.abs(x)
    found = tl.zeros([BLOCK_X], dtype=tl.int32)
    for i in range(0, N):
        v = tl.load(isin_ptr + i)
        found = found | (x == v).to(tl.int32)
    tl.store(out_ptr + row * N + tl.arange(0, BLOCK_X), found.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK_X = 128
        grid = (x.shape[0],)
        _abs_isin_kernel[grid](x, self.isin_input, out, N,
                               BLOCK_X=BLOCK_X)
        return out
