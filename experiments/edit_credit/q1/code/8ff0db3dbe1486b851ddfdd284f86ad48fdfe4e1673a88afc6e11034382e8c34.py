import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_kernel(X, OUT,
                    M, N,
                    dim,          # reduction dim (0 or 1)
                    TILE: tl.constexpr,
                    EPS):
    pid = tl.program_id(0)

    if dim == 0:
        # reduce over axis 0 (length M) -> output per column (N outputs), col = pid
        offs = tl.arange(0, TILE)
        acc = tl.zeros((TILE,), dtype=X.dtype.element_ty)
        acc2 = tl.zeros((TILE,), dtype=X.dtype.element_ty)
        base = X + pid  # element (0, pid); stride along rows is N
        for start in range(0, M, TILE):
            ptr = base + (start + offs) * N
            msk = (start + offs) < M
            v = tl.load(ptr, mask=msk, other=0.0)
            acc += v
            acc2 += v * v
        L = tl.cast(M, acc.dtype)
        mean = tl.sum(acc) / L
        var = (tl.sum(acc2) / (L - 1.0)) - (L * mean * mean) / (L - 1.0)
        var = tl.maximum(var, EPS)
        res = tl.sin(tl.sqrt(var))
        tl.store(OUT + pid, res)
    else:
        # dim==1: reduce over axis 1 (length N) -> output per row (M outputs), row = pid
        offs = tl.arange(0, TILE)
        acc = tl.zeros((TILE,), dtype=X.dtype.element_ty)
        acc2 = tl.zeros((TILE,), dtype=X.dtype.element_ty)
        base = X + pid * N
        for start in range(0, N, TILE):
            ptr = base + (start + offs)
            msk = (start + offs) < N
            v = tl.load(ptr, mask=msk, other=0.0)
            acc += v
            acc2 += v * v
        L = tl.cast(N, acc.dtype)
        mean = tl.sum(acc) / L
        var = (tl.sum(acc2) / (L - 1.0)) - (L * mean * mean) / (L - 1.0)
        var = tl.maximum(var, EPS)
        res = tl.sin(tl.sqrt(var))
        tl.store(OUT + pid, res)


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
            M, N,
            dim,
            TILE=TILE,
            EPS=1e-30,
        )
        return out
