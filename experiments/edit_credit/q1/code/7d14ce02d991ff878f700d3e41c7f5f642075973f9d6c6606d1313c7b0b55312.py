import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_cosine_kernel(
    Xp, Yp, Op,
    D, N,
    CLAMP_MIN, CLAMP_MAX,
    EPS,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per similarity vector over a row-major (N, D) layout.
    pid = tl.program_id(0)
    base = pid * D

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    x = tl.load(Xp + base + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, CLAMP_MIN), CLAMP_MAX)
    y = tl.load(Yp + base + offs, mask=mask, other=0.0)

    dot = tl.sum(x * y)
    nx = tl.sqrt(tl.sum(x * x))
    ny = tl.sqrt(tl.sum(y * y))
    val = dot / (nx * ny + EPS)

    tl.store(Op + pid, val, mask=pid < N)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, similarity_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.similarity_dim = similarity_dim

    def forward(self, x, y):
        dim = self.similarity_dim
        if dim < 0:
            dim = x.dim() + dim

        D = x.size(dim)

        # Move the similarity dim to the front and collapse the rest into N.
        perm = [dim] + [i for i in range(x.dim()) if i != dim]
        N = x.numel() // D
        out_shape = [x.size(i) for i in range(x.dim()) if i != dim]

        # Row-major (N, D) contiguous inputs; run the Triton kernel on CPU so
        # the per-vector reduction is exact and deterministic.
        x_c = x.cpu().contiguous().permute(perm).reshape(N, D)
        y_c = y.cpu().contiguous().permute(perm).reshape(N, D)
        out = torch.empty((N,), dtype=x.dtype, device="cpu")

        BLOCK_SIZE = triton.next_power_of_2(D)
        _clamp_cosine_kernel[(N,)](
            x_c, y_c, out,
            D, N,
            self.clamp_min, self.clamp_max,
            1e-8,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out.reshape(out_shape)
