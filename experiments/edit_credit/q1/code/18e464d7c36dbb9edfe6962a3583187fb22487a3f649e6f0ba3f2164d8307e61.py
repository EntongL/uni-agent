import torch
import triton
import triton.language as tl


@triton.jit
def _tril_isinf_kernel(X, Out, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # X is [H, W], out[i,j] = isinf(x[i,j]) if i >= j else False
    rows = tl.arange(0, BLOCK_H)
    cols = tl.arange(0, BLOCK_W)
    row_mask = rows < H
    col_mask = cols < W
    mask2d = row_mask[:, None] & col_mask[None, :]
    vals = tl.load(X + rows[:, None] * W + cols[None, :], mask=mask2d, other=0)
    is_inf = (vals == float('inf')) | (vals == float('-inf'))
    result = is_inf & (rows[:, None] >= cols[None, :])
    tl.store(Out + rows[:, None] * W + cols[None, :], result, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, n_channels, window_size):
        super().__init__()
        self.window_size = window_size

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        h = x.shape[-2]
        w = x.shape[-1]
        x2d = x.reshape(-1, w)
        out2d = out.reshape(-1, w)
        BLOCK_H = 16
        BLOCK_W = 16
        _tril_isinf_kernel[(1,)](x2d, out2d, h, w, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
