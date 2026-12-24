import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_kernel(x_ptr, index_ptr, out_ptr,
                      M, N, K,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * K
    mask = offs < total

    m = offs // K
    k = offs % K
    idx = tl.load(index_ptr + k, mask=mask, other=0)

    base = m * (2 * N)
    a = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
    b = tl.load(x_ptr + base + N + idx, mask=mask, other=0.0)

    res = tl.sigmoid(a) * b
    tl.store(out_ptr + offs, res, mask=mask)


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

        out = torch.empty((M, K), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 128
        total = M * K
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _glu_index_kernel[grid](x, self.index, out, M, N, K,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
