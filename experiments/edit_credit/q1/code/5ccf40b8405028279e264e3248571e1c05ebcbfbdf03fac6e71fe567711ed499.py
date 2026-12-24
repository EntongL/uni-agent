import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, FillValue, N, M,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid // M
    col = pid % M
    row_off = rows * tl.arange(0, BLOCK)
    col_off = col * BLOCK + tl.arange(0, BLOCK)
    mask = (row_off < N) & (col_off < M)
    ptr = X + row_off[:, None] * M + col_off[None, :]
    v = tl.load(ptr, mask=mask[:, None], other=0.0)
    v = tl.where(v == 0, tl.full([1], FillValue, dtype=v.dtype), v)
    tl.store(ptr, v, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n, c, h, w = x.shape
        total = n * c * h
        M = w
        grid = (total, 1)
        _masked_fill_kernel[grid](
            x, out, self.fill_value, n * c * h, w, BLOCK=128,
            num_warps=4,
        )
        return out
