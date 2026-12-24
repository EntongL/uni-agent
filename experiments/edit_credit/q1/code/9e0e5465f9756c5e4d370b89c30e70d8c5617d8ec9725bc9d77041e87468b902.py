import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rmsnorm_kernel(
    X,
    W,
    OUT,
    eps,
    M,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x_ptrs = X + row * N + offs
    x = tl.load(x_ptrs)
    x = tl.maximum(x, 0.0)  # ReLU, fp32 math
    var = tl.sum(x * x) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(W + offs)
    y = (x * rstd) * w
    out_ptrs = OUT + row * N + offs
    tl.store(out_ptrs, y.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()
        self.rms_norm = nn.RMSNorm(embedding_dim, eps)
        self.N = int(embedding_dim)
        self.eps = float(eps)
        # pad embedding_dim up to power of 2 for BLOCK_SIZE
        bs = 16
        while bs < self.N:
            bs *= 2
        self.BLOCK_SIZE = bs

    def forward(self, x):
        orig_shape = x.shape
        M = orig_shape[0]
        N = self.N
        xf = x.reshape(M, N)
        out = torch.empty_like(xf)
        w = self.rms_norm.weight
        # weight may be fp32/other; ensure contiguous fp matching; keep its dtype via element ops
        grid = (M,)
        _relu_rmsnorm_kernel[grid](
            xf, w, out, self.eps, M, N, BLOCK_SIZE=self.BLOCK_SIZE
        )
        return out.reshape(orig_shape)
