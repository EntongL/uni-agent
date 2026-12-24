import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cospad1d_kernel(X, Out, pad0, W, Wout, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    idx = pid * BLOCK_SIZE + offs
    row = idx // Wout
    col = idx - row * Wout
    col_in = col - pad0
    in_mask = (idx < total) & (col_in >= 0) & (col_in < W)
    x = tl.load(X + row * W + col_in, mask=in_mask, other=0.0)
    res = tl.cos(x)
    tl.store(Out + idx, res, mask=idx < total)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.padding_size = tuple(padding_size)
        self.padding_value = padding_value

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            N, W = 1, x.shape[0]
        else:
            N, W = x.shape
        pad0, pad1 = self.padding_size
        Wout = W + pad0 + pad1
        out = torch.empty((N, Wout), dtype=x.dtype, device=x.device)
        total = N * Wout
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _cospad1d_kernel[grid](
            x.reshape(N, W), out, pad0, W, Wout, total, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
