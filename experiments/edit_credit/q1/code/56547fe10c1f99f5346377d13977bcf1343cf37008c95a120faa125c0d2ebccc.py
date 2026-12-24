import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Out, K, Mean, BLOCK: tl.constexpr):
    # Each program reduces one contiguous row of the flattened [N, K] tensor.
    row = tl.program_id(0)
    base = X + row * K

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, K, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        v = tl.load(base + offs, mask=offs < K, other=0.0).to(tl.float32)
        acc += v

    m = tl.sum(acc, axis=0) / K
    tl.store(Out + row, m + Mean)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 4:
            N, C, H, W = x.shape
        else:
            N, C = x.shape
            H = W = 1
        K = C * H * W
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        grid = (N,)
        _flatten_mean_kernel[grid](x, out, K, float(self.mean.item()), BLOCK=1024)
        return out
