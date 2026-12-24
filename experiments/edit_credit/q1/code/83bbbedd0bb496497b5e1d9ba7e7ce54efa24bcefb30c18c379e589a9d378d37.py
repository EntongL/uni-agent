import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim0_kernel(X_ptr, OUT_ptr,
                        M, N,
                        BLOCK_M: tl.constexpr):
    col = tl.program_id(0)
    row_offsets = tl.arange(0, BLOCK_M)
    mask = row_offsets < M
    x_vals = tl.load(X_ptr + row_offsets * N + col, mask=mask)
    cs = tl.cumsum(x_vals, axis=0)
    tl.store(OUT_ptr + row_offsets * N + col, cs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        OUT = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        _cumsum_dim0_kernel[(N,)](x, OUT, M, N, BLOCK_M=BLOCK_M)
        return OUT
