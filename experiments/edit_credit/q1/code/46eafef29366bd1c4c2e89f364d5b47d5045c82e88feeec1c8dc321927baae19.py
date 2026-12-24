import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(x_ptr, other_ptr, out_ptr, input_size, other_size,
                 BLOCK_X: tl.constexpr, BLOCK_O: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_X)
    x = tl.load(x_ptr + row * input_size + cols, mask=cols < input_size,
                other=0.0)
    mask = cols < input_size
    found = tl.zeros([BLOCK_X], dtype=tl.int32)
    for o in range(0, other_size, BLOCK_O):
        ocols = tl.arange(0, BLOCK_O)
        ov = tl.load(other_ptr + o + ocols, mask=(o + ocols) < other_size,
                     other=0.0)
        found += tl.where((x[:, None] == ov[None, :]) & mask[:, None], 1, 0)
    res = tl.where(found > 0, 1.0, 0.0)
    tl.store(out_ptr + row * input_size + cols, res, mask=mask)


@triton.jit
def _matmul_kernel(a_ptr, w_ptr, out_ptr, n_cols, n_w,
                   BLOCK_N: tl.constexpr, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    nc = tl.arange(0, BLOCK_N)
    a = tl.load(a_ptr + row * n_cols + nc, mask=nc < n_cols, other=0.0)
    acc = tl.zeros([BLOCK_W], dtype=tl.float32)
    for w in range(0, n_w, BLOCK_W):
        wcols = tl.arange(0, BLOCK_W)
        wv = tl.load(w_ptr + w * n_cols + wcols, mask=(w + wcols) < n_w,
                     other=0.0)
        acc += tl.sum(a[:, None] * wv[None, :], axis=0)
    tl.store(out_ptr + row * n_w + tl.arange(0, BLOCK_W), acc,
             mask=tl.arange(0, BLOCK_W) < n_w)


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.input_size = input_size
        self.other_size = other_size
        self.matmul_size = matmul_size
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))

    def forward(self, x):
        isin_out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        _isin_kernel[(x.shape[0],)](
            x, self.other, isin_out, x.shape[1], self.other_size,
            BLOCK_X=32, BLOCK_O=32)
        out = torch.empty((x.shape[0], self.matmul_size[1]),
                          dtype=torch.float32, device=x.device)
        _matmul_kernel[(x.shape[0],)](
            isin_out, self.matmul_weight, out, x.shape[1], self.matmul_size[1],
            BLOCK_N=32, BLOCK_W=64)
        return out
