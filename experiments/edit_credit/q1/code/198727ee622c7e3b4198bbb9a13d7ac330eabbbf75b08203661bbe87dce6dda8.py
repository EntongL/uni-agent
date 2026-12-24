import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(X, Out, threshold,
                   M, N,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    all_lt = tl.full((), 1, dtype=tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=0.0)
        ok = tl.where(x < threshold, 1, 0)
        # masked-out lanes must not affect the all-reduce
        ok = tl.where(mask, ok, 1)
        all_lt = all_lt * tl.min(ok, 0)
    out_off = row * 1 + tl.arange(0, 1)
    tl.store(Out + out_off, all_lt, mask=out_off < 1)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, 1), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 64
        grid = (M,)
        _all_lt_kernel[grid](x, out, self.threshold, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
