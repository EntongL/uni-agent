import torch
import triton
import triton.language as tl


_F32NEG = -3.4028234663852886e+38


@triton.jit
def _sq_amax_contig(X, OUT, N_TOTAL, BLOCK_SIZE: tl.constexpr, K: tl.constexpr):
    # Single fused kernel. Program p owns contiguous flat slice [p*CHUNK, p*CHUNK+CHUNK),
    # CHUNK = K*BLOCK_SIZE. Unrolled tile loop squares + local amax, then atomic_max scalar.
    pid = tl.program_id(0)
    base = pid * (K * BLOCK_SIZE)
    NEG = -3.4028234663852886e+38
    acc = tl.full((BLOCK_SIZE,), NEG, dtype=X.dtype.element_ty)
    for i in tl.static_range(0, K):
        offs = base + i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N_TOTAL
        xv = tl.load(X + offs, mask=mask, other=0.0)
        sq = xv * xv
        acc = tl.maximum(acc, tl.where(mask, sq, NEG))
    r = tl.max(acc)
    tl.atomic_max(OUT, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.contiguous()
        N_TOTAL = int(xf.numel())
        dev = xf.device
        dt = xf.dtype

        BLOCK_SIZE = 1024
        K = 8
        CHUNK = BLOCK_SIZE * K
        NP = (N_TOTAL + CHUNK - 1) // CHUNK
        NP = int(NP)

        out = torch.full((), _F32NEG, device=dev, dtype=dt)

        _sq_amax_contig[(NP,)](xf, out, N_TOTAL, BLOCK_SIZE=BLOCK_SIZE, K=K)

        return out
