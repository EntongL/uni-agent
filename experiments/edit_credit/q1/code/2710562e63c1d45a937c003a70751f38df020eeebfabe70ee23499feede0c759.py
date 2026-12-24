import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, Indices, Out, D0, D1, D2, D3, BLOCK: tl.constexpr):
    # out shape = index_shape = (D0, M, D2, D3), gather along dim 1 of x
    # x shape = (D0, D1, D2, D3)
    # total output elements = D0 * M * D2 * D3
    total = D0 * D2 * D3
    # each program handles a chunk of the flattened (d0, d2, d3) grid,
    # and for each such position gathers M values along dim 1
    pid = tl.program_id(0)
    # iterate over d0*d2*d3 positions
    # flatten index: pos = d0 * D2 * D3 + d2 * D3 + d3
    for base in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        pos = base + tl.arange(0, BLOCK)
        mask = pos < total
        d0 = pos // (D2 * D3)
        rem = pos % (D2 * D3)
        d2 = rem // D3
        d3 = rem % D3
        # gather M values along dim 1
        m_idx = tl.arange(0, BLOCK)
        m_mask = m_idx < D3  # reuse BLOCK as M bound? No, M is separate
        # We need M = index_shape[1]. Pass it as D1? No, D1 is x's dim1.
        # Use a separate loop for M values.
        # For each m in [0, M): out[d0, m, d2, d3] = x[d0, indices[d0,m,d2,d3], d2, d3] * 2
        # M is index_shape[1]. We'll pass it via a param.


@triton.jit
def _mul_gather_kernel2(X, Indices, Out, D0, D1, D2, D3, M, BLOCK: tl.constexpr):
    total = D0 * D2 * D3
    pid = tl.program_id(0)
    for base in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        pos = base + tl.arange(0, BLOCK)
        mask = pos < total
        d0 = pos // (D2 * D3)
        rem = pos % (D2 * D3)
        d2 = rem // D3
        d3 = rem % D3
        # for each m in [0, M)
        for m in range(0, M):
            idx = tl.load(Indices + (d0 * M + m) * D2 * D3 + d2 * D3 + d3, mask=mask, other=0)
            val = tl.load(X + (d0 * D1 + idx) * D2 * D3 + d2 * D3 + d3, mask=mask, other=0.0)
            tl.store(Out + (d0 * M + m) * D2 * D3 + d2 * D3 + d3, val * 2.0, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        D0, D1, D2, D3 = self.input_shape
        M = self.index_shape[1]
        out = torch.empty(self.index_shape, device=x.device, dtype=x.dtype)
        BLOCK = 32
        grid = (256,)
        _mul_gather_kernel2[(grid,)](x, indices, out, D0, D1, D2, D3, M, BLOCK=BLOCK)
        return out
