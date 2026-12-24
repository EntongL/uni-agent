import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT, B, C, D, Dd, total):
    start = tl.program_id(0)
    step = tl.num_programs(0)
    for off_out in tl.range(start, total, step):
        r = off_out % D
        t = off_out // D
        q = t % C
        b = t // C
        idx = tl.load(IDX + off_out)
        off_x = (b * C + idx) * D + r
        val = tl.load(X + off_x)
        tl.store(OUT + off_out, val * 2.0)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        shape = list(x.shape)
        B, C, D = shape[0], shape[1], shape[2]
        Dd = B * C * D  # stride of gather_dim (dim 1)
        idx = indices.contiguous()
        out = torch.empty_like(idx, dtype=x.dtype)
        total = idx.numel()
        _mul_gather_kernel[(256,)](x, idx, out, B, C, D, Dd, total)
        return out
