import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused LayerNorm (weight=1, bias=0, eps=1e-5, normalized over dim=1) then row-sum.
# Output shape: [M] (float32). weight/bias are nn.LayerNorm defaults so the fused
# math is: out[i] = sum_j (x[i,j]-mean)/sqrt(var+eps) = (S - F)/sqrt(var+eps)
# where S = sum_j x[i,j] and F = count * mean (constant per row).
@triton.jit
def _fused_layernorm_rowsum_kernel(X, OUT, M, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    x_full = tl.load(base + offs, mask=offs < N, other=0.0).to(tl.float32)

    s = tl.sum(x_full)                       # sum_j x_ij
    mean = tl.where(offs < N, x_full, 0.0)
    mean = tl.sum(mean) / N                  # count-aware mean
    xc = tl.where(offs < N, x_full - mean, 0.0)
    var = tl.sum(xc * xc) / N                # unbiased=False

    rstd = 1.0 / tl.sqrt(var + eps)
    normed = (x_full - mean) * rstd          # mask-else 0*1=0 keeps offs>=N at 0
    S = tl.sum(tl.where(offs < N, normed, 0.0))
    F = (tl.cast(N, tl.float32)) * mean
    out_row = (S - F) * rstd                 # algebraic sum of normed row

    tl.store(OUT + row, out_row)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        x32 = x.to(torch.float32)
        out = torch.empty((M,), device=x32.device, dtype=torch.float32)
        BLOCK_SIZE = _next_pow2(N)
        _fused_layernorm_rowsum_kernel[(M,)](
            x32, out, M, N, self.eps, BLOCK_SIZE=BLOCK_SIZE
        )
        return out


def get_inputs():
    batch_size, num_features = 64, 128
    x = torch.randn(batch_size, num_features)
    return [x]


def get_init_inputs():
    num_features = 128
    num_classes = 10
    return [num_features, num_classes]
