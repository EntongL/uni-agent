import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_last_kernel(X, OUT, B, E, BLOCK_SIZE: tl.constexpr):
    # X is (B, C, H, W) contiguous. nn.Flatten() -> (B, E=C*H*W); mean over last dim.
    # out[b] = sum of X[b, :E] / E
    b = tl.program_id(0)
    chunk = tl.program_id(1)
    base = X + b * E + chunk * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < E
    x = tl.load(base + offs, mask=mask, other=0.0)
    tl.atomic_add(OUT + b, tl.sum(x))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        E = C * H * W
        BLOCK_SIZE = 1024
        nchunk = triton.cdiv(E, BLOCK_SIZE)

        out = torch.zeros((B,), device=x.device, dtype=x.dtype)
        _flatten_mean_last_kernel[(B, nchunk)](x, out, B, E, BLOCK_SIZE=BLOCK_SIZE)

        out = out / E
        return out + self.mean
