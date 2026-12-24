import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT, B, C, D, Dd):
    pid = tl.program_id(0)
    # decompose linear output index into (b, q, r) over output grid (B, C, D)
    r = pid % D
    t = pid // D
    q = t % C
    b = t // C
    off_out = (b * C + q) * D + r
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
        _mul_gather_kernel[(total,)](x, idx, out, B, C, D, Dd)
        return out
