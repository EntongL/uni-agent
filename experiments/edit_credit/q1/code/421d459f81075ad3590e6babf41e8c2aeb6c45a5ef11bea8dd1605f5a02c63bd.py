import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, M, N, FILL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.cdiv(M, BLOCK)
    row = pid // rows
    col = pid % rows
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    y = tl.where(x == 0, tl.full([BLOCK], FILL, dtype=x.dtype), x)
    tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape[0], x.shape[1]
        H, W = x.shape[2], x.shape[3]
        # Reshape to 2D: (M*H, N*W)
        flat_in = x.reshape(M * H, N * W)
        flat_out = out.reshape(M * H, N * W)
        total_cols = N * W
        BLOCK = 1024
        rows = tl.cdiv(total_cols, BLOCK)
        grid = (M * H * rows,)
        _masked_fill_kernel[grid](
            flat_in, flat_out, M * H, total_cols, self.fill_value,
            BLOCK=BLOCK,
        )
        return out
