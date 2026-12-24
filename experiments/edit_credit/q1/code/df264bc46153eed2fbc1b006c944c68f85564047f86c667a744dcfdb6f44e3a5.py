import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    X, W, B, Y,
    M, N, K,
    eps,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Row-tiled fused Linear + non-affine LayerNorm.
    # Y[m, n] = LayerNorm_m( sum_k X[m,k]*W[n,k] + B[n] )
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    m_mask = offs_m < M
    base = X + offs_m[:, None] * K

    # ---- GEMM: acc[BM, BN] = X[BM,K] @ W[BN,K]^T + B[BN] ----
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        kmask = offs_k < K
        a = tl.load(base + offs_k[None, :], mask=m_mask[:, None] & kmask[None, :], other=0.0)
        w_ptrs = W + tl.arange(0, BN)[:, None] * K + offs_k[None, :]
        bmat = tl.load(w_ptrs, mask=kmask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(bmat))
    bvec = tl.load(B + tl.arange(0, BN), mask=tl.arange(0, BN) < N, other=0.0)
    acc += bvec[None, :]

    # ---- non-affine LayerNorm over the N features (full row in this tile) ----
    mean = tl.sum(acc, axis=1) / N
    xc = acc - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / N
    rstd = tl.rsqrt(var + eps)
    out = xc * rstd[:, None]

    y_ptrs = Y + offs_m[:, None] * N + tl.arange(0, BN)[None, :]
    tl.store(y_ptrs, out.to(Y.dtype.element_ty), mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.wgt = []
        self.bia = []
        for i in range(num_layers):
            fin = input_dim if i == 0 else hidden_dim
            fout = hidden_dim
            # nn.Linear weight has shape [out_features, in_features]; keep that layout.
            w = torch.randn(fout, fin) * (1.0 / fin ** 0.5)
            b = torch.randn(fout)
            self.wgt.append(nn.Parameter(w))
            self.bia.append(nn.Parameter(b))
        self.eps = 1e-5

    def forward(self, x):
        BM, BN, BK = 64, 64, 32
        for i in range(self.num_layers):
            w = self.wgt[i].to(x.device)
            b = self.bia[i].to(x.device)
            M, K = x.shape
            N = w.shape[0]
            y = torch.empty((M, N), dtype=x.dtype, device=x.device)
            _linear_kernel[(triton.cdiv(M, BM),)](
                x, w, b, y,
                M, N, K, self.eps,
                BM=BM, BN=BN, BK=BK,
            )
            x = y
        return x


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
