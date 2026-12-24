import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, M, OUT,
                         N_IN, D_IN, N_OUT, D_OUT,
                         TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, TILE)
    mask = offs < D_OUT

    base = X + pid * N_IN
    s = tl.zeros((), dtype=tl.float32)
    cnt = tl.zeros((), dtype=tl.float32)
    for start in range(0, N_IN, TILE):
        idx = start + offs
        m = idx < N_IN
        v = tl.load(base + idx, mask=m, other=0.0)
        s += tl.sum(v)
        cnt += tl.sum(m.to(tl.float32))

    mean = s / cnt
    mval = tl.load(M)
    out = (mean + mval).to(OUT.dtype.element_ty)
    optr = OUT + pid * D_OUT + offs
    tl.store(optr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = self.flatten(x)
        if self.mean_dim == 0:
            out = torch.empty((1,), dtype=x.dtype, device=x.device)
            N_IN = x.shape[1]
            grid = (1,)
        else:
            out = torch.empty((x.shape[0],), dtype=x.dtype, device=x.device)
            N_IN = x.numel() // x.shape[0]
            grid = (x.shape[0],)

        _flatten_mean_kernel[grid](
            x, self.mean, out,
            N_IN, out.shape[0], N_IN, out.shape[0],
            TILE=1024,
        )
        return out
