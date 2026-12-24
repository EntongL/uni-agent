import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, FillValue, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n_blocks = tl.cdiv(N, BLOCK)
    for i in range(0, n_blocks):
        col = i * BLOCK + tl.arange(0, BLOCK)
        row = pid
        mask = col < N
        ptr = X + row * N + col
        val = tl.load(ptr, mask=mask, other=0.0)
        result = tl.where(val == 0, FillValue, val)
        tl.store(Out + row * N + col, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        rows = x.shape[0]
        cols = x.shape[1]
        total = x.numel()
        # reshape to 2D [rows, cols] view for the kernel
        x2d = x.reshape(rows, -1)
        out2d = out.reshape(rows, -1)
        BLOCK = 256
        grid = (rows,)
        _masked_fill_kernel[grid](
            x2d, out2d, self.fill_value, x2d.shape[1], BLOCK=BLOCK
        )
        return out
