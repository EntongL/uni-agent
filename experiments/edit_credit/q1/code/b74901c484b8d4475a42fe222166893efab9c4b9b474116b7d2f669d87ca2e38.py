import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_kernel(X, Y, Out,
                       B, N,
                       EPS, CLAMP_MIN, CLAMP_MAX,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x_ptrs = X + pid * N + offs
    y_ptrs = Y + pid * N + offs

    x = tl.load(x_ptrs, mask=mask, other=0.0)
    y = tl.load(y_ptrs, mask=mask, other=0.0)

    x = tl.clamp(x, CLAMP_MIN, CLAMP_MAX)

    dot_xy = tl.sum(x * y)
    dot_xx = tl.sum(x * x)
    dot_yy = tl.sum(y * y)

    denom = tl.sqrt(dot_xx * dot_yy) + EPS
    sim = dot_xy / denom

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

        # General path: only the last dim is the similarity dim for this op.
        if self.similarity_dim == x.dim() - 1:
            N = x.shape[-1]
            flat = x.view(-1, N)
            flat_y = y.view(-1, N)
            out = torch.empty(flat.shape[0], dtype=x.dtype, device=x.device)
            grid = (flat.shape[0],)
            _cosine_sim_kernel[grid](
                flat, flat_y, out,
                flat.shape[0], N,
                1e-8, float(self.clamp_min), float(self.clamp_max),
                BLOCK_SIZE=_next_pow2(N),
            )
            return out.view(x.shape[:-1])

        # Fallback for other dims: permute so similarity dim is last.
        perm = list(range(x.dim()))
        perm[self.similarity_dim], perm[-1] = perm[-1], perm[self.similarity_dim]
        x_t = x.permute(perm).contiguous()
        y_t = y.permute(perm).contiguous()
        N = x_t.shape[-1]
        flat = x_t.view(-1, N)
        flat_y = y_t.view(-1, N)
        out = torch.empty(flat.shape[0], dtype=x_t.dtype, device=x_t.device)
        grid = (flat.shape[0],)
        _cosine_sim_kernel[grid](
            flat, flat_y, out,
            flat.shape[0], N,
            1e-8, float(self.clamp_min), float(self.clamp_max),
            BLOCK_SIZE=_next_pow2(N),
        )
        out = out.view(x_t.shape[:-1])
        inv = list(range(x.dim()))
        inv[self.similarity_dim], inv[-1] = inv[-1], inv[self.similarity_dim]
        return out.permute(inv)
