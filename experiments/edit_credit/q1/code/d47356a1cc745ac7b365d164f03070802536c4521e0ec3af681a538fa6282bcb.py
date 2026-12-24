import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_rsqrt_kernel(
    X, Y, OUT,
    embedding_dim,
    BLOCK_E: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = X + row * embedding_dim
    y_base = Y + row * embedding_dim

    dot_acc = tl.zeros((BLOCK_E,), dtype=X.dtype.element_ty)
    nx_sq_acc = tl.zeros((BLOCK_E,), dtype=X.dtype.element_ty)
    ny_sq_acc = tl.zeros((BLOCK_E,), dtype=X.dtype.element_ty)

    offs = tl.arange(0, BLOCK_E)
    mask = offs < embedding_dim
    xb = tl.load(x_base + offs, mask=mask, other=0.0)
    yb = tl.load(y_base + offs, mask=mask, other=0.0)

    xxf = xb * xb
    yyf = yb * yb
    dotv = xb * yb

    nx_sq = tl.sum(xxf, 0)
    ny_sq = tl.sum(yyf, 0)
    dot_sum = tl.sum(dotv, 0)

    nx = tl.sqrt(nx_sq)
    ny = tl.sqrt(ny_sq)
    nx_c = tl.maximum(nx, EPS)
    ny_c = tl.maximum(ny, EPS)

    similarity = dot_sum / (nx_c * ny_c)
    norm = tl.rsqrt(nx_sq * ny_sq)
    res = similarity * norm

    tl.store(OUT + row, res)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x, y):
        batch_size = x.shape[0]
        ED = self.embedding_dim
        out = torch.empty((batch_size,), device=x.device, dtype=x.dtype)

        # pick a power-of-two block covering embedding_dim
        BLOCK_E = triton.next_power_of_2(ED)
        _cosine_rsqrt_kernel[(batch_size,)](
            x, y, out,
            ED,
            BLOCK_E=BLOCK_E,
            EPS=1e-8,
        )
        return out
