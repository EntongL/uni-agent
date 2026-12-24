import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_kernel(x_ptr, index_ptr, out_ptr,
                      M, N, K, total,
                      BLOCK_SIZE: tl.constexpr):
    nprog = tl.num_programs(0)
    base_off = tl.program_id(0) * BLOCK_SIZE
    step = nprog * BLOCK_SIZE
    for t in range(base_off, total, step):
        offs = t + tl.arange(0, BLOCK_SIZE)
        mask = offs < total

        m = offs // K
        k = offs % K
        idx = tl.load(index_ptr + k, mask=mask, other=0)

        xbase = m * (2 * N)
        a = tl.load(x_ptr + xbase + idx, mask=mask, other=0.0)
        b = tl.load(x_ptr + xbase + N + idx, mask=mask, other=0.0)

        sig = 1.0 / (1.0 + tl.exp(-a))
        res = sig * b
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.register_buffer("index", torch.tensor(range(index_size), dtype=torch.long))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.input_size // 2
        K = self.index_size
        total = M * K

        out = torch.empty((M, K), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 64
        _glu_index_kernel[(256,)](x, self.index, out, M, N, K, total,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out
