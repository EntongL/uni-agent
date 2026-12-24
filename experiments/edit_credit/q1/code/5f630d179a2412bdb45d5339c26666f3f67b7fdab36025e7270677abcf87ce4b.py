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
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)

    row = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    col = tl.arange(0, BLOCK_D)
    rmask = row < N
    cmask = col < D
    mask = rmask[:, None] & cmask[None, :]

    ptr = row[:, None] * D + col[None, :]

    x = tl.load(Xp + ptr, mask=mask, other=0.0)
    y = tl.load(Yp + ptr, mask=mask, other=0.0)

    # Clamp x, zero out masked lanes so they never contribute to the reduction.
    xc = tl.minimum(tl.maximum(x, CLAMP_MIN), CLAMP_MAX)
    xc = tl.where(mask, xc, 0.0)
    yc = tl.where(mask, y, 0.0)

    dot = tl.sum(xc * yc, axis=1)
    nx = tl.sqrt(tl.sum(xc * xc, axis=1))
    ny = tl.sqrt(tl.sum(yc * yc, axis=1))
    val = dot / (nx * ny + EPS)

    tl.store(Op + row, val, mask=rmask)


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
        x2 = x.contiguous()
        y2 = y.contiguous()

        # Move the similarity dim to the front and collapse the rest into N.
        perm = [dim] + [i for i in range(x2.dim()) if i != dim]
        x_moved = x2.permute(perm).contiguous()
        y_moved = y2.permute(perm).contiguous()
        N = x_moved.numel() // D
        x_flat = x_moved.reshape(N, D)
        y_flat = y_moved.reshape(N, D)

        out_shape = [x.size(i) for i in range(x.dim()) if i != dim]

        out = torch.empty((N,), dtype=x.dtype, device=x.device)

        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 1
        while BLOCK_N < N:
            BLOCK_N *= 2

        _clamp_cosine_kernel[(N // BLOCK_N,)](
            x_flat, y_flat, out,
            D, N,
            self.clamp_min, self.clamp_max,
            1e-8,
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
        )

        return out.reshape(out_shape)


if __name__ == "__main__":
    import torch.nn.functional as F

    class Ref(nn.Module):
        def __init__(self, clamp_min, clamp_max, similarity_dim):
            super().__init__()
            self.clamp_min = clamp_min
            self.clamp_max = clamp_max
            self.similarity_dim = similarity_dim

        def forward(self, x, y):
            x = torch.clamp(x, min=self.clamp_min, max=self.clamp_max)
            return F.cosine_similarity(x, y, dim=self.similarity_dim)

    for bs, vd in [(16, 128), (1, 1), (5, 33)]:
        for dim in [1, 0]:
            ref = Ref(-1.0, 1.0, dim)
            mine = ModelNew(-1.0, 1.0, dim)
            x = torch.randn(bs, vd)
            y = torch.randn(bs, vd)
            r = ref(x, y)
            m = mine(x, y)
            print("dim", dim, "shape", tuple(r.shape), "maxerr",
                  (r - m).abs().max().item())
