import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT, C, D, total):
    # torch.gather(x, dim=1, idx):  out[i, j, k] = x[i, idx[i, j, k], k]
    # x contiguous (B, C, D):  x[i, c, k] -> i*(C*D) + c*D + k
    # idx contiguous (B, C2, D): idx[i, j, k] -> i*(C2*D) + j*D + k
    start = tl.program_id(0)
    step = tl.num_programs(0)
    for off_out in tl.range(start, total, step):
        k = off_out % D
        m = off_out // D
        j = m % C
        i = m // C
        idx = tl.load(IDX + off_out)
        off_x = i * (C * D) + idx * D + k
        val = tl.load(X + off_x)
        tl.store(OUT + off_out, val * 2.0)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        C, D = self.input_shape[1], self.input_shape[2]
        idx = indices.contiguous()
        out = torch.empty_like(idx, dtype=x.dtype)
        total = idx.numel()
        _mul_gather_kernel[(256,)](x, idx, out, C, D, total)
        return out
