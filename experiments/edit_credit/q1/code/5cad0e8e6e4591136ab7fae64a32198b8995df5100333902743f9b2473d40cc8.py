import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(X, Out, THRESHOLD, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("inf"))
    lt = (x < THRESHOLD)
    # masked-out positions must not break the AND; use True there
    lt = tl.where(mask, lt, True)
    all_lt = tl.min(lt.to(tl.int32))
    out = (all_lt == 1)
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, 1), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _all_lt_kernel[(B,)](x, out, self.threshold, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
