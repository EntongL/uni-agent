import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# y = tril( Linear2( relu( Linear1(x) ) ), diag )      fused into ONE kernel.
#
#   h[i,k]   = relu( sum_j x[i,j] * W1[k,j] + b1[k] )          k in [0,N2)
#   pre[i,m] = sum_k h[i,k] * W2[m,k] + b2[m]                   m in [0,N3)
#   y[i,m]   = pre[i,m]  if  m <= i + diag  else  0
#
# nn.Linear parameter tensors are kept (identical state_dict keys to reference)
# so their values match; all arithmetic runs in a single Triton launch.
# ---------------------------------------------------------------------------


@triton.jit
def _fused_seq_relu_lin2_tril(
    X, W1, B1, W2, B2, Y,
    M,            # batch rows
    N1,           # in feats of lin1  (= x cols, reduction j)
    N2,           # hidden feats      (= reduction k)
    N3,           # out feats of lin2 (= y cols m)
    DIAG,
    BM: tl.constexpr, BN: tl.constexpr,
    BK1: tl.constexpr, BK2: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)          # output feature m
    rk1 = tl.arange(0, BK1)
    rk2 = tl.arange(0, BK2)

    acc_y = tl.zeros((BM, BN), dtype=X.dtype.element_ty)

    # Loop over hidden k-slices; for each, fully reduce h over all j, then
    # accumulate the second-GEMM partial dot with the matching W2 slice.
    for k0 in tl.range(0, N2, BK2):
        hacc = tl.zeros((BM, BK2), dtype=X.dtype.element_ty)
        for j0 in tl.range(0, N1, BK1):
            # a : X[rm, j0:j0+BK1]            (BM, BK1)
            a_ptrs = X + rm[:, None] * N1 + (j0 + rk1)[None, :]
            a = tl.load(a_ptrs)
            # w1 : W1[k0+k2, j0+j1]           (BK2, BK1)  -> trans -> (BK1, BK2)
            wk = k0 + rk2
            wj = j0 + rk1
            w1_ptrs = W1 + wk[:, None] * N1 + wj[None, :]
            w1 = tl.load(w1_ptrs)
            hacc = tl.dot(a, tl.trans(w1), hacc)      # (BM, BK2)

        b1s = tl.load(B1 + k0 + rk2)                  # (BK2,)
        hs = tl.maximum(hacc + b1s[None, :], 0.0)     # relu, (BM, BK2)

        # w2 : W2[rn, k0+k2]                      (BN, BK2) -> trans -> (BK2, BN)
        w2_ptrs = W2 + rn[:, None] * N2 + (k0 + rk2)[None, :]
        w2 = tl.load(w2_ptrs)
        acc_y = tl.dot(hs, tl.trans(w2), acc_y)       # (BM, BN)

    b2s = tl.load(B2 + rn)                            # (BN,)
    acc_y = acc_y + b2s[None, :]

    # torch.tril(x, diagonal=d): keep (i, j) iff j <= i + d
    keep = (rn[None, :] <= rm[:, None] + DIAG)
    acc_y = tl.where(keep, acc_y, 0.0)

    out_ptrs = Y + rm[:, None] * N3 + rn[None, :]
    tl.store(out_ptrs, acc_y)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2, num_features3, diagonal):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(num_features1, num_features2),
            nn.ReLU(),
            nn.Linear(num_features2, num_features3),
        )
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        M, N1 = x.shape
        W1 = self.sequential[0].weight      # (N2, N1)
        b1 = self.sequential[0].bias        # (N2,)
        W2 = self.sequential[2].weight      # (N3, N2)
        b2 = self.sequential[2].bias        # (N3,)
        N2 = W1.shape[0]
        N3 = W2.shape[0]

        y = torch.empty((M, N3), device=x.device, dtype=x.dtype)

        # One n-block spanning the whole (small) N3 feature axis so each x
        # row-block materialises h exactly once; larger BM amortises h work.
        BM = 64
        BN = max(16, int(triton.next_power_of_2(N3)))
        BK1 = 32
        BK2 = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N3, BN))
        _fused_seq_relu_lin2_tril[grid](
            x, W1, b1, W2, b2, y,
            M, N1, N2, N3, int(self.diagonal),
            BM=BM, BN=BN, BK1=BK1, BK2=BK2,
        )
        return y


batch_size = 128
num_features1 = 256
num_features2 = 128
num_features3 = 64
diagonal = -1


def get_inputs():
    return [torch.randn(batch_size, num_features1)]


def get_init_inputs():
    return [num_features1, num_features2, num_features3, diagonal]
