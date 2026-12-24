import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _trans2d(A):
    # 2-D tile transpose via axis flips (tl.trans is unavailable in this dialect).
    return tl.flip(tl.flip(A, 0), 1)


@triton.jit
def _mlp_layernorm_kernel(
    X,
    W0, B0,
    W1, B1,
    W2, B2,
    OUT,
    M, N0, N1, N2,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    n_cols = tl.arange(0, BLOCK_N)
    k0 = tl.arange(0, BLOCK_K)

    # ---- layer 0: y0[m,n] = sum_k x[m,k]*W0[n,k] + b0[n] ; layernorm over N0 ----
    x_ptrs = X + rows[:, None] * N0 + k0[None, :]
    w0_ptrs = W0 + n_cols[:, None] * N0 + k0[None, :]
    acc0 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, N0, BLOCK_K):
        xk = tl.load(x_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)
        w0k = tl.load(w0_ptrs).to(tl.float32)
        acc0 += tl.sum(xk * _trans2d(w0k), axis=1)
        x_ptrs += BLOCK_K
        w0_ptrs += BLOCK_K
    b0 = tl.load(B0 + n_cols).to(tl.float32)
    y0 = acc0 + b0[None, :]

    mean0 = tl.sum(y0, axis=1) / N0
    xc0 = y0 - mean0[:, None]
    var0 = tl.sum(xc0 * xc0, axis=1) / N0
    rstd0 = 1.0 / tl.sqrt(var0 + eps)
    h0 = (xc0 * rstd0[:, None]).to(X.dtype.element_ty)

    # ---- layer 1: y1[m,n] = sum_k h0[m,k]*W1[n,k] + b1[n] ; layernorm over N1 ----
    w1_ptrs = W1 + n_cols[:, None] * N1 + k0[None, :]
    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, N1, BLOCK_K):
        w1k = tl.load(w1_ptrs).to(tl.float32)
        acc1 += tl.sum(h0.to(tl.float32) * _trans2d(w1k), axis=1)
        w1_ptrs += BLOCK_K
    b1 = tl.load(B1 + n_cols).to(tl.float32)
    y1 = acc1 + b1[None, :]

    mean1 = tl.sum(y1, axis=1) / N1
    xc1 = y1 - mean1[:, None]
    var1 = tl.sum(xc1 * xc1, axis=1) / N1
    rstd1 = 1.0 / tl.sqrt(var1 + eps)
    h1 = (xc1 * rstd1[:, None]).to(X.dtype.element_ty)

    # ---- layer 2: y2[m,n] = sum_k h1[m,k]*W2[n,k] + b2[n] ; layernorm over N2 ----
    w2_ptrs = W2 + n_cols[:, None] * N2 + k0[None, :]
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, N2, BLOCK_K):
        w2k = tl.load(w2_ptrs).to(tl.float32)
        acc2 += tl.sum(h1.to(tl.float32) * _trans2d(w2k), axis=1)
        w2_ptrs += BLOCK_K
    b2 = tl.load(B2 + n_cols).to(tl.float32)
    y2 = acc2 + b2[None, :]

    mean2 = tl.sum(y2, axis=1) / N2
    xc2 = y2 - mean2[:, None]
    var2 = tl.sum(xc2 * xc2, axis=1) / N2
    rstd2 = 1.0 / tl.sqrt(var2 + eps)
    out = (xc2 * rstd2[:, None]).to(X.dtype.element_ty)

    out_ptrs = OUT + rows[:, None] * N2 + n_cols[None, :]
    tl.store(out_ptrs, out, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.W0 = nn.Parameter(torch.empty(hidden_dim, input_dim))
        self.b0 = nn.Parameter(torch.empty(hidden_dim))
        self.W1 = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.empty(hidden_dim))
        self.W2 = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        self.b2 = nn.Parameter(torch.empty(hidden_dim))
        nn.init.kaiming_uniform_(self.W0, a=5 ** 0.5)
        nn.init.kaiming_uniform_(self.W1, a=5 ** 0.5)
        nn.init.kaiming_uniform_(self.W2, a=5 ** 0.5)
        std0 = 1.0 / (input_dim ** 0.5)
        std1 = 1.0 / (hidden_dim ** 0.5)
        nn.init.uniform_(self.b0, -std0, std0)
        nn.init.uniform_(self.b1, -std1, std1)
        nn.init.uniform_(self.b2, -std1, std1)
        self.hidden_dim = hidden_dim

    def forward(self, x):
        M, N0 = x.shape
        N1 = N2 = self.hidden_dim
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M),)
        _mlp_layernorm_kernel[grid](
            x,
            self.W0, self.b0,
            self.W1, self.b1,
            self.W2, self.b2,
            out,
            M, N0, N1, N2,
            1e-5,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
