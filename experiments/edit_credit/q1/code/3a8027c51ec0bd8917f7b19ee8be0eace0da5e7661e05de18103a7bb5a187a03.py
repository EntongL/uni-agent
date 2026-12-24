import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_kernel(X, Y, Out, N,
                       EPS, CLAMP_MIN, CLAMP_MAX,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + pid * N + offs, mask=mask, other=0.0)
    y = tl.load(Y + pid * N + offs, mask=mask, other=0.0)

    x = tl.clamp(x, CLAMP_MIN, CLAMP_MAX)

    dot_xy = tl.sum(x * y)
    dot_xx = tl.sum(x * x)
    dot_yy = tl.sum(y * y)

    sim = dot_xy / (tl.sqrt(dot_xx * dot_yy) + EPS)

    tl.store(Out + pid, sim)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, similarity_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.similarity_dim = similarity_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        ndim = x.dim()
        sd = self.similarity_dim

        # Permute so the similarity dim is last; contiguous() folds the
        # remaining dims into a single batch axis, giving a (B, N) layout.
        if sd != ndim - 1:
            perm = list(range(ndim))
            perm[sd], perm[-1] = perm[-1], perm[sd]
            x_t = x.permute(perm).contiguous()
            y_t = y.permute(perm).contiguous()
        else:
            x_t = x
            y_t = y

        N = x_t.shape[-1]
        B = x_t.numel() // N
        out_flat = torch.empty(B, dtype=x.dtype, device=x.device)

        _cosine_sim_kernel[(B,)](
            x_t, y_t, out_flat, N,
            1e-8, float(self.clamp_min), float(self.clamp_max),
            BLOCK_SIZE=_next_pow2(N),
        )

        # Reshape back to the original shape with the similarity dim removed.
        out = out_flat.view(x_t.shape[:-1])
        if sd != ndim - 1:
            inv = list(range(ndim))
            inv[sd], inv[-1] = inv[-1], inv[sd]
            return out.permute(inv)
        shape = list(x.shape)
        del shape[sd]
        return out.view(shape)
