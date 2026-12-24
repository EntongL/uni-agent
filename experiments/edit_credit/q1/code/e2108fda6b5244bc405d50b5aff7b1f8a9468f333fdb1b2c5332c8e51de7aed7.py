import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_kernel(X, OUT,
                    M, N, K,
                    dim,          # reduction dim (0 or 1)
                    TILE: tl.constexpr,
                    EPS):
    # Output index over the reduced-out dim's partner.
    # For dim==0: reduce over axis 0 (length M) -> output per column (N outputs).
    # For dim==1: reduce over axis 1 (length N) -> output per row (M outputs).
    pid = tl.program_id(0)

    if dim == 0:
        # output col = pid, iterate rows
        offs_out = pid
        offs_red = tl.arange(0, TILE)
        mask_r = offs_red < M
        acc = tl.zeros((TILE,), dtype=X.dtype.element_ty)
        acc2 = tl.zeros((TILE,), dtype=X.dtype.element_ty)
        for start in range(0, M, TILE):
            rr = start + offs_red
            msk = rr < M
            ptr = X + rr[:, None] * N + offs_out
            v = tl.load(ptr, mask=msk[:, None], other=0.0)
            acc += v
            acc2 += v * v
        L = tl.cast(M, acc.dtype)
        mean = tl.sum(acc) / L
        mean2 = tl.sum(acc2) / L
        # unbiased variance (ddof=1): sum((x-mean)^2)/(L-1) = sum(x^2)/(L-1) - L*mean^2/(L-1)
        var = (tl.sum(acc2) / (L - 1.0)) - (L * mean * mean) / (L - 1.0)
        var = tl.maximum(var, EPS)
        res = tl.sin(tl.sqrt(var))
        tl.store(OUT + offs_out, res)
    else:
        # dim==1: reduce over axis 1 (length N) -> output per row (M outputs)
        offs_out = pid
        offs_red = tl.arange(0, TILE)
        acc = tl.zeros((TILE,), dtype=X.dtype.element_ty)
        acc2 = tl.zeros((TILE,), dtype=X.dtype.element_ty)
        for start in range(0, N, TILE):
            cc = start + offs_red
            msk = cc < N
            ptr = X + offs_out * N + cc[None, :]
            v = tl.load(ptr, mask=msk[None, :], other=0.0)
            acc += v
            acc2 += v * v
        L = tl.cast(N, acc.dtype)
        mean = tl.sum(acc) / L
        var = (tl.sum(acc2) / (L - 1.0)) - (L * mean * mean) / (L - 1.0)
        var = tl.maximum(var, EPS)
        res = tl.sin(tl.sqrt(var))
        tl.store(OUT + offs_out, res)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        dim = self.dim
        if dim == 0:
            out_shape = (N,)
            num_out = N
        else:
            out_shape = (M,)
            num_out = M
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        LRED = M if dim == 0 else N
        TILE = 32
        if LRED <= 32:
            TILE = 32
        elif LRED <= 64:
            TILE = 64
        elif LRED <= 128:
            TILE = 128
        elif LRED <= 256:
            TILE = 256
        else:
            TILE = 256

        grid = (num_out,)
        _std_sin_kernel[grid](
            x, out,
            M, N, 0,
            dim,
            TILE=TILE,
            EPS=1e-30,
        )
        return out
