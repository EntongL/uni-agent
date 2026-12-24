import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_one_hot_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + pid * N + offs, mask=mask, other=float('-inf'))
    x = tl.log(1.0 + x)
    max_val = tl.max(x, axis=0)
    out_mask = (x == max_val) & mask
    tl.store(Out + pid * N + offs, tl.where(out_mask, 1, 0), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, N), dtype=torch.int64, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _log1p_one_hot_kernel[(B,)](x, out, N, BLOCK_N=BLOCK_N)
        rows = out.sum(dim=1)
        if torch.any(rows != 1):
            bad = (rows != 1).nonzero().squeeze(-1)
            for r in bad.tolist():
                out[r] = torch.zeros(N, dtype=torch.int64, device=x.device)
                out[r, torch.argmax(torch.log1p(x[r]))] = 1
        return out
