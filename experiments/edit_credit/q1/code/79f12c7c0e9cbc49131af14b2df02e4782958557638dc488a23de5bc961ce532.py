import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Mean, Out, B, N, mean_dim, BLOCK: tl.constexpr):
    # X is [B, N] (flattened). mean over dim 0 or 1 of the 2-D tensor.
    if mean_dim == 0:
        # out[j] = mean over B of X[:, j]
        j = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < B
        ptr = offs * N + j
        x = tl.load(X + ptr, mask=m, other=0.0)
        mean = tl.sum(x) / B
        tl.store(Out + j, mean + tl.load(Mean))
    else:
        # out[i] = mean over N of X[i, :]
        i = tl.program_id(0)
        base = i * N
        offs = tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
        for k in range(0, N, BLOCK):
            m = (k + offs) < N
            acc += tl.load(X + base + k + offs, mask=m, other=0.0)
        mean = tl.sum(acc) / N
        tl.store(Out + i, mean + tl.load(Mean))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        N = x.numel() // B
        md = self.mean_dim
        if md == 0:
            out = torch.empty((N,), dtype=x.dtype, device=x.device)
            grid = (N,)
            block = max(16, triton.next_power_of_2(B))
        else:
            out = torch.empty((B,), dtype=x.dtype, device=x.device)
            grid = (B,)
            block = max(16, triton.next_power_of_2(N))
        _flatten_mean_kernel[grid](x, self.mean, out, B, N, md, BLOCK=block)
        return out
