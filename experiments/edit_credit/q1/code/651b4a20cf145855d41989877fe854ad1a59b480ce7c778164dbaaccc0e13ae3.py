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
def _argsort_kernel(X, OUT, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * N + offs)
    xf = x.to(tl.float32)
    nf = (x != x) | (x == float('inf')) | (x == -float('inf'))
    gtf = ((x > threshold) & (not nf)).to(tl.float32)
    ggf = ((x >= threshold) & (not nf)).to(tl.float32)
    nff = nf.to(tl.float32)
    idxf = offs.to(tl.float32)

    # Distinct key reproducing torch.argsort ascending, stable, NaN-last.
    BIG = 1e20
    key = gtf * xf + ggf * (xf + idxf * 0.5) + nff * (BIG + idxf * 0.5)

    # rank[i] = # { j : key_j < key_i } + # { j : key_j == key_i and j < i }
    #   (per-element in-register sum over j; no full pairwise matrix -> fits UB budget).
    lt = tl.cumsum((key[None, :] < key[:, None]).to(tl.float32), axis=1)
    lt2 = tl.cumsum((key[None, :] == key[:, None]).to(tl.float32)
                    & (offs[None, :] < offs[:, None]), axis=1)
    rank = tl.sum(lt, axis=1) + tl.sum(lt2, axis=1)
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
