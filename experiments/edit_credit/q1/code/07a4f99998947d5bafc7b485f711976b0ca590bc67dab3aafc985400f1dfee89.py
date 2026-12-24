import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_mean_kernel(
    X_ptr,
    Mean_ptr,
    M_ptr,
    C,
    H,
    W,
    BLOCK: tl.constexpr,
):
    # one program per batch row; M_ptr[b] = mean of x[b, :, :, :]
    b = tl.program_id(0)
    base = X_ptr + b * (C * H * W)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, C * H * W, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < C * H * W
        v = tl.load(base + idx, mask=mask, other=0.0)
        acc += v
    mval = tl.sum(acc) / (C * H * W)
    mean_scalar = tl.load(Mean_ptr)
    tl.store(M_ptr + b, mval + mean_scalar)


@triton.jit
def _broadcast_kernel(
    M_ptr,
    Out_ptr,
    C,
    H,
    W,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    mval = tl.load(M_ptr + b)
    idx = tl.arange(0, BLOCK)
    mask = idx < C * H * W
    tl.store(Out_ptr + b * (C * H * W) + idx, mval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C * H * W), dtype=x.dtype, device=x.device)
        mrow = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        _row_mean_kernel[(B,)](x, self.mean, mrow, C, H, W, BLOCK=BLOCK)
        _broadcast_kernel[(B,)](mrow, out, C, H, W, BLOCK=BLOCK)
        return out
