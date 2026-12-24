import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, Indices, Out, D1, D2D3, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    d2d3 = D2D3
    # each program handles one (d0, d2) pair; d3 tiled
    d2 = pid % 32
    d0 = pid // 32
    for d3_start in range(0, 32, BLOCK):
        d3 = d3_start + tl.arange(0, BLOCK)
        # gather index shape (D0, D2, D3) -> indices[d0, d2, d3]
        idx = tl.load(Indices + d0 * 10 * 32 + d2 * 32 + d3)
        # x shape (D0, D1, D2, D3): x[d0, idx, d2, d3]
        xval = tl.load(X + (d0 * D1 + idx) * 32 + d2 * 32 + d3)
        tl.store(Out + d0 * 32 * 32 + d2 * 32 + d3, xval * 2.0)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        out = torch.empty_like(indices)
        d0 = x.shape[0]
        d1 = x.shape[1]
        grid = (d0 * 32,)
        _mul_gather_kernel[grid](x, indices, out, d1, 32 * 32, BLOCK=32)
        return out
