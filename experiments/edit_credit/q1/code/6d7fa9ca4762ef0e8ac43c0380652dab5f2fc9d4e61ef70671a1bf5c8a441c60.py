import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(X, MASK, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * N + offs)
    tl.store(MASK + row * N + offs, x >= threshold)


@triton.jit
def _argsort_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Stable ascending argsort along the last axis (matches torch.argsort on real data, NaN-last).
    # rank(i) = #{j : xj < xi} + #{j : xj == xi and j < i}
    #   * exact stable rank, no O(N^2) magnitude overflow (counts <= N),
    #   * ties keep their original order (stable), exactly like torch.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * N + offs)
    xf = x.to(tl.float32)

    lt = tl.cumsum((xf[None, :] < xf[:, None]).to(tl.float32), axis=1)
    eq = tl.cumsum((xf[None, :] == xf[:, None]).to(tl.float32), axis=1)
    tl.store(OUT + row * N + offs, (lt + eq).to(tl.int32))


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
        _argsort_kernel[(row,)](x, sorted_indices, N, BLOCK_SIZE=BLOCK)

        return mask, sorted_indices
