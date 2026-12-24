import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, M, OUT,
                         D, S, P,
                         TILE: tl.constexpr):
    pid = tl.program_id(0)
    base = X + pid * S
    s = tl.zeros((), dtype=tl.float32)
    for start in range(0, D, TILE):
        offs = start + tl.arange(0, TILE)
        m = offs < D
        v = tl.load(base + offs * P, mask=m, other=0.0)
        s += tl.sum(v)

    mean = s / D
    mval = tl.load(M)
    tl.store(OUT + pid, (mean + mval).to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        md = self.mean_dim
        if md == 0:
            # mean over the flattened last dim -> single scalar
            B, R = x.shape
            out = torch.empty((1,), dtype=x.dtype, device=x.device)
            D = R
            P = 1
            S = 0
            grid = (1,)
        else:
            # mean over the channel (second) dim of the original 4D tensor.
            # The row is C*H*W contiguous; channel c samples the strided
            # positions c*(H*W), (c+1)*(H*W), ...  with D=C values.
            B, C, H, W = x.shape
            out = torch.empty((B,), dtype=x.dtype, device=x.device)
            D = C
            P = H * W
            S = C * H * W
            grid = (B,)

        _flatten_mean_kernel[grid](
            x, self.mean, out,
            D, S, P,
            TILE=1024,
        )
        return out
