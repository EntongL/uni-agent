import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_probe(
    X, OUT, W, B,
    N, C, HW, eps,
    BLOCK_SIZE: tl.constexpr,
):
    # grid (C,). Per-channel math (mean/var per channel), but element read/
    # reduce/store addresses use swapped N,C strides: n->HW, c->N (HW contig).
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    wv = tl.load(W + c)
    bv = tl.load(B + c)

    mean = tl.zeros((), dtype=X.dtype.element_ty)
    var = tl.zeros((), dtype=X.dtype.element_ty)
    for i in range(0, N * HW, BLOCK_SIZE):
        base = i + offs
        m = base < N * HW
        idx = c + base % HW + (base // HW) * N
        x = tl.load(X + idx, mask=m, other=0.0)
        mean += tl.sum(x)
        var += tl.sum(x * x)
    mean = mean / (N * HW)
    var = var / (N * HW) - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for i in range(0, N * HW, BLOCK_SIZE):
        base = i + offs
        m = base < N * HW
        idx = c + base % HW + (base // HW) * N
        x = tl.load(X + idx, mask=m, other=0.0)
        y = (x - mean) * rstd * wv + bv
        tl.store(OUT + idx, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_groups = num_features
        self.num_channels = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        _gn_probe[(C,)](
            x2, out, self.weight, self.bias,
            N, C, HW, self.eps,
            BLOCK_SIZE=1024,
        )
        return out
