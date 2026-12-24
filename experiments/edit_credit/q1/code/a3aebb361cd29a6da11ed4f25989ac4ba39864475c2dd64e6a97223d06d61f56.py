import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    X_ptr,
    Mean_ptr,
    Out_ptr,
    C,
    H,
    W,
    M,  # C*H*W, elements per batch row
):
    # one program per batch row; Out_ptr[b] = mean of x[b, :, :, :] + mean
    b = tl.program_id(0)
    base = X_ptr + b * M
    acc = 0.0
    for i in range(0, M):
        acc += tl.load(base + i)
    mval = acc / M
    mean_scalar = tl.load(Mean_ptr)
    tl.store(Out_ptr + b, mval + mean_scalar)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B, C, H, W = x.shape
        M = C * H * W
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        _flatten_mean_kernel[(B,)](x, self.mean, out, C, H, W, M)
        return out
