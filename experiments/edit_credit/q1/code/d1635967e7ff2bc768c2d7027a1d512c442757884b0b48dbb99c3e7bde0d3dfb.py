import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, gluptr,
                M, N,
                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N
    mask = offs < total

    m = offs // N
    j = offs % N
    base = m * (2 * N)
    a = tl.load(x_ptr + base + j, mask=mask, other=0.0)
    b = tl.load(x_ptr + base + N + j, mask=mask, other=0.0)
    res = tl.sigmoid(a) * b
    tl.store(gluptr + offs, res, mask=mask)


@triton.jit
def _select_kernel(glu_ptr, index_ptr, out_ptr,
                   M, N, K,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * K
    mask = offs < total

    m = offs // K
    k = offs % K
    idx = tl.load(index_ptr + k, mask=mask, other=0)
    val = tl.load(glu_ptr + m * N + idx, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.input_size // 2
        K = self.index_size

        gl = torch.empty((M, N), dtype=x.dtype, device=x.device)
        out = torch.empty((M, K), dtype=x.dtype, device=x.device)

        BS1 = 128
        _glu_kernel[(triton.cdiv(M * N, BS1),)](x, gl, M, N, BLOCK_SIZE=BS1)
        BS2 = 128
        _select_kernel[(triton.cdiv(M * K, BS2),)](gl, self.index, out, M, N, K, BLOCK_SIZE=BS2)
        return out
