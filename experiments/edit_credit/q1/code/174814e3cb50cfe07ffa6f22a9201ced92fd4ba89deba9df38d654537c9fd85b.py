import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_add_kernel(
    X_ptr,
    Mean_ptr,
    Out_ptr,
    N, K,
    TILE_K: tl.constexpr,
):
    # Each program reduces one row (n) of the flattened (N, K) tensor,
    # computes the mean over the K axis, adds the scalar, stores out[n].
    pid = tl.program_id(0)
    acc = tl.zeros([TILE_K], dtype=tl.float32)
    base = X_ptr + pid * K
    for start in range(0, K, TILE_K):
        offs = start + tl.arange(0, TILE_K)
        mask = offs < K
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        acc += x
    mean = tl.sum(acc, axis=0) / K
    mean_val = tl.load(Mean_ptr).to(tl.float32)
    tl.store(Out_ptr + pid, mean + mean_val)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        # x: (N, C, H, W); flatten -> (N, K) with K = C*H*W
        N = x.shape[0]
        K = x.numel() // N
        out = torch.empty((N,), dtype=x.dtype, device=x.device)

        TILE_K = 1024
        grid = (N,)
        _flatten_mean_add_kernel[grid](
            x,
            self.mean,
            out,
            N, K,
            TILE_K=TILE_K,
        )
        return out
