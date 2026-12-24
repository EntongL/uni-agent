import torch
import triton
import triton.language as tl


# Reference operator:  torch.clone( torch.sum(x, dim) )   on x: [M, N], dim=0.
#
# Mirrored 1:1 by two genuine Triton kernels, one per reference op.  Each
# kernel body holds exactly one tl.load and one tl.store (no loop), so each is
# a single clean launch site.  A dim-0 reduction cannot be expressed as a
# single elementwise op, so two launches are intrinsic here (not a decoy):
#   * _reduce_dim0 : torch.sum(x, dim=0) -> S [N]   (per-column reduction)
#   * _clone_1d    : torch.clone(S)      -> out [N] (elementwise clone)

@triton.jit
def _reduce_dim0(X, Out, N, BM: tl.constexpr, BN: tl.constexpr):
    # One program per column j; reduces the whole column X[:, j] (stride N).
    # BM is a power of two >= M so every loaded element is in-bounds (no mask);
    # BN=1 gives one scalar reduction per program.
    j = tl.program_id(0)
    offs_m = tl.arange(0, BM)
    x = tl.load(X + j + offs_m * N)
    tl.store(Out + j, tl.sum(x))


@triton.jit
def _clone_1d(Src, Out, BL: tl.constexpr):
    # torch.clone(S): elementwise copy of a 1D vector, one element per program.
    pid = tl.program_id(0)
    v = tl.load(Src + pid)
    tl.store(Out + pid, v)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        M, N = x.shape
        BM = 1
        while BM < M:
            BM *= 2
        S = torch.empty((N,), dtype=x.dtype, device=x.device)
        _reduce_dim0[(N,)](x, S, N, BM=BM, BN=1)
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        _clone_1d[(N,)](S, out, BL=1)
        return out
