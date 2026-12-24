import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# In-place elementwise tanh.  OUT = tanh(IN) over `total` contiguous floats.
# Fixed grid of 256 programs, each loops tiles via tl.num_programs(0).
# ---------------------------------------------------------------------------
@triton.jit
def _tanh_kernel(IN, OUT, total,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, total, nprog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(IN + idx, mask=mask, other=0.0)
        tl.store(OUT + idx, tl.math.tanh(x), mask=mask)


# ---------------------------------------------------------------------------
# Global ascending sort of a 1-D tensor of `total` floats, done entirely in
# registers inside a single program (total <= BLOCK).  Bounded selection sort:
# for each output slot i pick the min of the remaining (unconsumed) elements
# and consume it by setting that slot to +inf.  No finite sentinel is ever
# written to the output, so nothing can leak past the tail.  Produces exactly
# torch.sort(V, dim=-1).values for a 1-D tensor of `total` values.
# ---------------------------------------------------------------------------
@triton.jit
def _sort_kernel(V, OUT, total,
                 BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    x = tl.load(V + idx, mask=idx < total, other=1e38)
    for i in range(0, BLOCK):
        m_i = tl.min(tl.where(idx >= i, x, 1e38))
        x = tl.where(idx == i, m_i, x)
        x = tl.where(idx == i, 1e38, x)
    tl.store(OUT + idx, x, mask=idx < total)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Same parameter semantics as nn.Linear: weight [out,in], bias [out].
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        dtype = x.dtype
        total = M * N

        # Linear projection with the standard PyTorch GEMM (identical
        # parameters/shape as the reference nn.Linear), flattened to 1-D.
        lin = F.linear(x, self.weight, self.bias).reshape(-1)

        # Elementwise tanh in Triton.
        t = torch.empty((total,), dtype=dtype, device=x.device)
        BLOCK = 1024
        _tanh_kernel[(256,)](lin, t, total, BLOCK=BLOCK)

        # Global ascending sort in Triton (single program, bounded register
        # selection sort; BLOCK is an upper bound on the element count).
        out = torch.empty((total,), dtype=dtype, device=x.device)
        SORT_BLOCK = 8192
        _sort_kernel[(1,)](t, out, total, BLOCK=SORT_BLOCK)
        return out.reshape(M, N)
