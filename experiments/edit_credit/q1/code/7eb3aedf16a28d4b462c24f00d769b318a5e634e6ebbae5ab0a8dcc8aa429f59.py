import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rmsnorm_kernel(
    x_ptr,          # *fp32 [M, N]
    w_ptr,          # *fp32 [N]
    out_ptr,        # *fp32 [M, N]
    eps,
    N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, N)

    x = tl.load(x_ptr + row * N + cols)
    x = tl.maximum(x, 0.0)          # relu

    mean_sq = tl.sum(x * x) / N
    rstd = 1.0 / tl.sqrt(mean_sq + eps)

    w = tl.load(w_ptr + cols)
    out = x * rstd * w

    tl.store(out_ptr + row * N + cols, out)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()
        self.rms_norm = nn.RMSNorm(embedding_dim, eps)
        self._eps = float(eps)
        self._N = int(embedding_dim)

    def forward(self, x):
        M, N = x.shape
        w = self.rms_norm.weight
        out = torch.empty_like(x)
        _relu_rmsnorm_kernel[(M,)](x, w, out, self._eps, N)
        return out
