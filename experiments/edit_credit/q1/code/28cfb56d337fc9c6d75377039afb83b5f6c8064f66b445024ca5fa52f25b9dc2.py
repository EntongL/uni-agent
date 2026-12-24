import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels implementing  y = tril( Linear2( relu( Linear1(x) ) ), diag )
#
# Linear layers:  out = x @ W^T + b     (W has shape (out_f, in_f), row-major)
# We KEEP the reference nn.Linear parameter tensors so their values match the
# reference model exactly (state_dict keys identical), while the arithmetic is
# carried out in Triton.
# ---------------------------------------------------------------------------


@triton.jit
def _linear_relu_kernel(
    X, W, B, H,          # X:(M,K) in, W:(N,K) row-major, B:(N,), H:(M,N) out
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    APPLY_RELU: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    a_ptrs = X + rm[:, None] * K + tl.arange(0, BK)[None, :]
    # W is (N, K); we need W[n, k] -> tile Wt[k, n] = W[rn, rk] transposed
    b_ptrs = W + rn[:, None] * K + tl.arange(0, BK)[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)                      # (BM, BK)
        w = tl.load(b_ptrs)                      # (BN, BK)
        acc += tl.dot(a, tl.trans(w))            # (BM, BN)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(B + rn)                       # (BN,)
    acc = acc + bias[None, :]

    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)

    out_ptrs = H + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc)


@triton.jit
def _linear_tril_kernel(
    H, W, B, Y,          # H:(M,K) in, W:(N,K) row-major, B:(N,), Y:(M,N) out
    M, N, K,
    DIAG,                # python int diagonal offset for tril mask
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    a_ptrs = H + rm[:, None] * K + tl.arange(0, BK)[None, :]
    b_ptrs = W + rn[:, None] * K + tl.arange(0, BK)[None, :]

    acc = tl.zeros((BM, BN), dtype=H.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        w = tl.load(b_ptrs)
        acc += tl.dot(a, tl.trans(w))
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(B + rn)
    acc = acc + bias[None, :]

    # torch.tril(x, diagonal=d) keeps element (i, j) iff j <= i + d
    keep = (rn[None, :] <= rm[:, None] + DIAG)
    acc = tl.where(keep, acc, 0.0)

    out_ptrs = Y + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2, num_features3, diagonal):
        super().__init__()
        # Identical parameter structure / init distribution to reference so that
        # state_dict keys (sequential.0.weight, ...) line up for syncing.
        self.sequential = nn.Sequential(
            nn.Linear(num_features1, num_features2),
            nn.ReLU(),
            nn.Linear(num_features2, num_features3),
        )
        self.diagonal = diagonal
        self.n1 = num_features1
        self.n2 = num_features2
        self.n3 = num_features3

    def forward(self, x):
        x = x.contiguous()
        Bt, K1 = x.shape
        W1 = self.sequential[0].weight      # (N2, N1)
        b1 = self.sequential[0].bias        # (N2,)
        W2 = self.sequential[2].weight      # (N3, N2)
        b2 = self.sequential[2].bias        # (N3,)
        N2 = W1.shape[0]
        N3 = W2.shape[0]

        h = torch.empty((Bt, N2), device=x.device, dtype=x.dtype)
        y = torch.empty((Bt, N3), device=x.device, dtype=x.dtype)

        # Linear1 + ReLU  -> h  (M=Bt, N=N2, K=N1)
        BM1, BN1, BK1 = 64, 64, 64
        grid1 = (triton.cdiv(Bt, BM1), triton.cdiv(N2, BN1))
        _linear_relu_kernel[grid1](
            x, W1, b1, h, Bt, N2, K1,
            BM=BM1, BN=BN1, BK=BK1, APPLY_RELU=True,
        )

        # Linear2 + tril  -> y  (M=Bt, N=N3, K=N2)
        BM2, BN2, BK2 = 64, 64, 64
        grid2 = (triton.cdiv(Bt, BM2), triton.cdiv(N3, BN2))
        _linear_tril_kernel[grid2](
            h, W2, b2, y, Bt, N3, N2,
            int(self.diagonal),
            BM=BM2, BN=BN2, BK=BK2,
        )
        return y


# Convenience globals mirroring the reference so get_inputs/get_init_inputs work.
batch_size = 128
num_features1 = 256
num_features2 = 128
num_features3 = 64
diagonal = -1


def get_inputs():
    return [torch.randn(batch_size, num_features1)]


def get_init_inputs():
    return [num_features1, num_features2, num_features3, diagonal]
