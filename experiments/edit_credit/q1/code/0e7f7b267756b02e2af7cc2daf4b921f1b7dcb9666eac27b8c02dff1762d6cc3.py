import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, idx_ptr, out_ptr, N, P,
                       BLOCK: tl.constexpr):
    # x: (B, N, P) contiguous, gather along dim 1
    # idx: (B, M, P)
    b = tl.program_id(0)
    m = tl.program_id(1)
    p = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    p_mask = p < P
    idx = tl.load(idx_ptr + (b * N + m) * P + p, mask=p_mask, other=0)
    val = tl.load(x_ptr + (b * N + idx) * P + p, mask=p_mask, other=0.0)
    tl.store(out_ptr + (b * N + m) * P + p, val * 2.0, mask=p_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        out = torch.empty_like(indices)
        B, N = x.shape[0], x.shape[1]
        P = x.shape[2] * x.shape[3]
        BLOCK = 64
        grid = (B, indices.shape[1], P // BLOCK)
        _mul_gather_kernel[grid](x, indices, out, N, P, BLOCK=BLOCK)
        return out
