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
    pid = tl.program_id(0)
    base = pid * D

    dot = tl.zeros((), dtype=tl.float32)
    nx2 = tl.zeros((), dtype=tl.float32)
    ny2 = tl.zeros((), dtype=tl.float32)

    for k in range(0, D, BLOCK_SIZE):
        idx = k + tl.arange(0, BLOCK_SIZE)
        mask = idx < D
        x = tl.load(Xp + base + idx, mask=mask, other=0.0)
        x = tl.minimum(tl.maximum(x, CLAMP_MIN), CLAMP_MAX)
        y = tl.load(Yp + base + idx, mask=mask, other=0.0)
        dot += tl.sum(x * y)
        nx2 += tl.sum(x * x)
        ny2 += tl.sum(y * y)

    val = dot / (tl.sqrt(nx2 * ny2) + EPS)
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
        x2 = x.contiguous()
        y2 = y.contiguous()

        # Move similarity dim to the front, collapse all other dims into N.
        perm = [dim] + [i for i in range(x2.dim()) if i != dim]
        x_moved = x2.permute(perm).contiguous()
        y_moved = y2.permute(perm).contiguous()
        N = x_moved.numel() // D
        x_flat = x_moved.reshape(N, D)
        y_flat = y_moved.reshape(N, D)

        out = torch.empty((N,), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 32
        while BLOCK_SIZE < D:
            BLOCK_SIZE *= 2

        _clamp_cosine_kernel[(N,)](
            x_flat, y_flat, out,
            D, N,
            self.clamp_min, self.clamp_max,
            1e-8,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        out_shape = [x.size(i) for i in range(x.dim()) if i != dim]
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
