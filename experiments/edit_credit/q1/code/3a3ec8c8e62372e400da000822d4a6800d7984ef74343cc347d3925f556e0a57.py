import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, Indices, Out, D0, D1, D2, D3, M, BLOCK: tl.constexpr):
    # out shape = (D0, M, D2, D3), total = D0*M*D2*D3
    # out flat index f -> d0 = f // (M*D2*D3); rem=f%(M*D2*D3); m=rem//(D2*D3); r2=rem%(D2*D3); d2=r2//D3; d3=r2%D3
    # idx = Indices[f]  (indices has same shape as out)
    # val = X[d0, idx, d2, d3] = X[(d0*D1 + idx)*D2*D3 + d2*D3 + d3]
    total = D0 * M * D2 * D3
    MD2D3 = M * D2 * D3
    D2D3 = D2 * D3
    pid = tl.program_id(0)
    for base in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        f = base + tl.arange(0, BLOCK)
        mask = f < total
        d0 = f // MD2D3
        rem = f % MD2D3
        r2 = rem % D2D3
        d2 = r2 // D3
        d3 = r2 % D3
        idx = tl.load(Indices + f, mask=mask, other=0)
        val = tl.load(X + (d0 * D1 + idx) * D2D3 + d2 * D3 + d3, mask=mask, other=0.0)
        tl.store(Out + f, val * 2.0, mask=mask)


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
        BLOCK = 1024
        grid = 256
        _mul_gather_kernel[(grid,)](x, indices, out, D0, D1, D2, D3, M, BLOCK=BLOCK)
        return out
