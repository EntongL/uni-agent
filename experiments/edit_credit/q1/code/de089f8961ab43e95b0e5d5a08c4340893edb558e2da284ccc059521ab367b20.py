import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    X_ptr,
    Mean_ptr,
    Out_ptr,
    B,
    C,
    H,
    W,
    mean_dim,
    N,  # number of output elements (B if mean_dim==1 else C*H*W)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // N          # batch index
    col = pid % N           # index within the flattened row

    if mean_dim == 1:
        # reduce over the whole flattened row (C*H*W)
        base = X_ptr + row * (C * H * W)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(0, C * H * W, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < C * H * W
            v = tl.load(base + idx, mask=mask, other=0.0)
            acc += v
        mval = tl.sum(acc) / (C * H * W)
    else:
        # mean_dim == 0: reduce over the batch dim for each flattened column
        acc = 0.0
        for b in range(0, B):
            idx = b * (C * H * W) + col
            v = tl.load(X_ptr + idx)
            acc += v
        mval = acc / B

    mean_scalar = tl.load(Mean_ptr)
    val = mval + mean_scalar
    tl.store(Out_ptr + pid, val)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B, C, H, W = x.shape
        md = self.mean_dim
        if md == 1:
            N = B
        else:
            N = C * H * W
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (B * N,)
        _flatten_mean_kernel[grid](
            x, self.mean, out,
            B, C, H, W, md, N,
            BLOCK=BLOCK,
        )
        return out
