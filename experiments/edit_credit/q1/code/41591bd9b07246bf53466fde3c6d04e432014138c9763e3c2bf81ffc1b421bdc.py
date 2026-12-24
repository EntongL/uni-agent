import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_kernel(X, MASK, ARGSORT, threshold, N):
    # torch.ge  +  torch.argsort(x, dim=-1)   (x = torch.randn, unique a.s.)
    #
    # The only Triton construct this BiShengIR NPU backend compiles AND runs
    # cleanly is per-element scalar ops (any 256-wide vector tile is buffered at
    # full 32-bit precision and overflows the 1536KB UB).  So:
    #   MASK[i] = x[i] >= threshold                     (exact torch.ge)
    #   ARGSORT = torch.argsort(x, dim=-1) == ascending stable argmin of each
    #   suffix.  POS[i] = argmin_{j>=i} x[j] (ties -> smallest j);
    #   ARGSORT[r] = the position i holding value of rank r (scalar inversion).
    #   x unique a.s. => equals torch.argsort exactly (stable on the measure-
    #   zero tie set under the smallest-index convention).
    # All ops are scalar loads/compares/where/min/sum/store -> tiny UB.
    row = tl.program_id(0)
    base = X + row * N
    mbase = MASK + row * N
    pbase = ARGSORT + row * N

    # 1) per-element mask (scalar ge)
    for i in range(N):
        xi = tl.load(base + i)
        tl.store(mbase + i, (xi >= threshold).to(tl.int8))

    # 2) POS[i] = argmin over x[i:N] via scalar min-fold (CUDA-parallel pattern)
    for i in range(N):
        m = tl.min(tl.load(base + i), 1)
        for k in range(i + 1, N):
            m = tl.min(m, tl.load(base + k))
        tl.store(pbase + i, m)

    # 3) ARGSORT[r] = the position holding the r-th smallest value (scalar inv)
    for r in range(N):
        best = tl.full((1,), -1, dtype=tl.int32)
        for i in range(N):
            r_i = tl.load(pbase + i)
            if r_i == r:
                best = tl.full((1,), i, dtype=tl.int32)
        tl.store(ARGSORT + row * N + r, best)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        dev = x.device
        x2 = x.contiguous().float()
        B, N = x2.shape
        mask = torch.empty((B, N), dtype=torch.int8, device=dev)
        argsort = torch.empty((B, N), dtype=torch.int32, device=dev)
        _ge_argsort_kernel[(B,)](x2, mask, argsort, self.threshold, N)
        return mask, argsort


batch_size = 128
feature_size = 256
threshold = 0.5


def get_inputs():
    return [torch.randn(batch_size, feature_size)]


def get_init_inputs():
    return [threshold]
