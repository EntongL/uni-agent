import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(X, MASK, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * N + offs)
    m = x >= threshold
    tl.store(MASK + row * N + offs, m)


@triton.jit
def _argsort_kernel(X, OUT, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * N + offs)
    xg = x >= threshold

    # Key that reproduces torch.argsort(x, dim=-1) (ascending, stable, NaN last).
    #   key = (not isnan)*BIG + (xg)*(x) + (not xg)*BIG + (not xg)*(idx*eps)
    isnan = (x != x).to(tl.float32)
    idxf = offs.to(tl.float32)
    xgf = xg.to(tl.float32)
    BIG = 2.0
    eps = 0.5
    key = (1.0 - isnan) * BIG \
        + xgf * x \
        + (1.0 - xgf) * BIG \
        + (1.0 - xgf) * (idxf * eps)

    # Stable ascending argsort via per-position rank counting.
    lt = (key[None, :] < key[:, None]).to(tl.int32)
    tie = ((key[None, :] == key[:, None]) & (offs[None, :] < offs[:, None])).to(tl.int32)
    rank = tl.sum(lt + tie, axis=1)
    tl.store(OUT + row * N + offs, rank.to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[-1]
        row = x.numel() // N
        BLOCK = triton.next_power_of_2(N)

        mask = torch.empty_like(x, dtype=torch.bool)
        sorted_indices = torch.empty_like(x, dtype=torch.int32)

        _ge_kernel[(row,)](x, mask, self.threshold, N, BLOCK_SIZE=BLOCK)
        _argsort_kernel[(row,)](x, sorted_indices, self.threshold, N, BLOCK_SIZE=BLOCK)

        return mask, sorted_indices
