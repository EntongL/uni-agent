import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stack_fused(
    X,          # (N, C, L) contiguous input
    W,          # affine gamma (C,) or dummy
    B,          # affine beta (C,) or dummy
    OUT,        # (2N, C, L) contiguous output
    N, C, L,
    eps,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    # One program per feature channel c. Self-contained: reduce over the (N, L)
    # plane for this channel, then normalize and scatter into both stacked halves.
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_L)
    lmask = offs < L
    n_stride = C * L
    total = N * L

    # ---- pass 1: per-channel mean and biased (MLE, /n) batch variance ----
    acc1 = tl.zeros((), dtype=tl.float32)
    acc2 = tl.zeros((), dtype=tl.float32)
    for n in tl.range(N):
        base = n * n_stride + c * L
        xv = tl.load(X + base + offs, mask=lmask, other=0.0).to(tl.float32)
        acc1 += tl.sum(xv)
        acc2 += tl.sum(xv * xv)
    mean = acc1 / total
    var = acc2 / total - mean * mean
    invstd = 1.0 / tl.sqrt(var + eps)

    gamma = tl.load(W + c).to(tl.float32) if HAS_W else 1.0
    beta = tl.load(B + c).to(tl.float32) if HAS_B else 0.0

    # ---- pass 2: normalize each (n, c) row, write to both stacked halves ----
    for n in tl.range(N):
        base = n * n_stride + c * L
        xv = tl.load(X + base + offs, mask=lmask, other=0.0).to(tl.float32)
        y = (xv - mean) * invstd
        if HAS_W:
            y = y * gamma
        if HAS_B:
            y = y + beta
        y = y.to(OUT.dtype.element_ty)
        row0 = n * n_stride + c * L
        row1 = (N + n) * n_stride + c * L
        tl.store(OUT + row0 + offs, y, mask=lmask)
        tl.store(OUT + row1 + offs, y, mask=lmask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-05, momentum: float = 0.1,
                 affine: bool = True, track_running_stats: bool = True):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(
            num_features, eps=eps, momentum=momentum,
            affine=affine, track_running_stats=track_running_stats,
        )
        self._eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn = self.batch_norm
        x2 = x.contiguous()
        N = x2.shape[0]
        C = bn.num_features
        L = x2.shape[2]
        out = torch.empty((2 * N, C, L), device=x2.device, dtype=x2.dtype)

        HAS_W = bn.affine and bn.weight is not None
        HAS_B = bn.affine and bn.bias is not None
        W = bn.weight if HAS_W else x2
        B = bn.bias if HAS_B else x2

        BLOCK_L = triton.next_power_of_2(L)
        _bn_stack_fused[(C,)](
            x2, W, B, out,
            N, C, L, self._eps,
            HAS_W=HAS_W, HAS_B=HAS_B,
            BLOCK_L=BLOCK_L,
        )
        return out
