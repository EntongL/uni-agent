import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sig_ge05_kernel(Xp, Op, n_rows, COLS: tl.constexpr):
    r = tl.arange(0, COLS)
    rm = r < COLS
    for row in tl.range(0, n_rows):
        base = row * COLS
        x = tl.load(Xp + base + r, mask=rm)
        e = tl.exp(-x)
        s = 1.0 / (1.0 + e)
        out = (s >= 0.5)
        tl.store(Op + base + r, out, mask=rm)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        x_shape = x.shape
        cols = x_shape[-1]
        x_2d = x.reshape(-1, cols)
        n_rows = x_2d.shape[0]
        out = torch.empty((n_rows, cols), device=x.device, dtype=torch.bool)
        grid = (1,)
        _sig_ge05_kernel[grid](x_2d, out, n_rows, COLS=cols)
        return out.reshape(x_shape)
