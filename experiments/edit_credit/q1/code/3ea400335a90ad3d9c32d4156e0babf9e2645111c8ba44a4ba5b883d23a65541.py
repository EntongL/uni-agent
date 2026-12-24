import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(
    X, W, B, Y,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Y[M, N] = X[M, K] @ W[N, K]^T + B[N]
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    m_mask = offs_m < M
    base = X + offs_m[:, None] * K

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

    y_ptrs = Y + offs_m[:, None] * N + tl.arange(0, BN)[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=m_mask[:, None])


@triton.jit
def _layernorm_kernel(
    X, Y,
    N,
    eps,
    BLOCK: tl.constexpr,
):
    # Non-affine LayerNorm over the N features of each row.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    y = xc * rstd
    tl.store(Y + row * N + offs, y.to(Y.dtype.element_ty), mask=mask)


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
            lin = torch.empty((M, N), dtype=x.dtype, device=x.device)
            _gemm_kernel[(triton.cdiv(M, BM),)](
                x, w, b, lin, M, N, K,
                BM=BM, BN=BN, BK=BK,
            )
            y = torch.empty_like(lin)
            _layernorm_kernel[(M,)](
                lin, y, N, self.eps,
                BLOCK=triton.next_power_of_2(N),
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
