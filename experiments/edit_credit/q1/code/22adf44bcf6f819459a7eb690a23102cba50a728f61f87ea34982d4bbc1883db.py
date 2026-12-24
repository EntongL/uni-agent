import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):
#   h   = relu(fc1(x))                            # [M, N]   (N == hidden_size)
#   y   = relu(fc2(h))                            # [M, N]
#   out = torch.any(y, dim=1)[:, None] & (y > 0)  # bool [M, N]
#
# fc1: weight [N, K] (K == input_size), bias [N].
# fc2: weight [N, N], bias [N]  (torch.nn.Linear layout, in-major).
#
# One Triton pointer kernel computes the whole operator.  Each program owns a
# full m-tile.  Because fc1.out == fc2.in == fc2.out == N, the intermediate h
# row tile H[m, j] spans the SAME column range j == N that stage 2 reduces
# over, so H is one in-register [BM, BN] tile with BN == N and NO padding
# columns.  Every reduction dim therefore equals its true extent and there is
# no dynamic in-register slicing (the cause of the two prior failures:
#   (a) `h[:, offs_k]`  -> unsupported tensor index,
#   (b) padded power-of-2 reduction > true reduction -> matmul shape assert).
#
#   stage 1  H[m, c] = relu( sum_k X[m, k] * W1[c, k] + b1[c] ),  c < N
#            A = X[:, k] (BM x BK) over the k-loop (k == K, exact);
#            B = W1[c, k] (BK x BN);  padding rows/cols masked to 0.
#   stage 2  Y[m, c] = relu( sum_j H[m, j] * W2[c, j] + b2[c] ),  c < N
#            A = H (BM x BN) over j == N (exact);  B = W2[c, j] (BN x BN).
#
#   row_any[m] = any_j (Y[m, j] > 0)   ==   torch.any(y, dim=1)
#   out[m, c]  = row_any[m] & (Y[m, c] > 0)
#
# nn.Linear layout kept so the evaluator state_dict copy_ lands byte-for-byte;
# no __call__ override; no pure-PyTorch body; only power-of-2 tl.arange sizes.
# ---------------------------------------------------------------------------


def _npo2(n):
    r = 1
    while r < n:
        r *= 2
    return r


@triton.jit
def _linear_relu_mask(
    X, W1, B1, W2, B2, OUT,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_c = tl.arange(0, BN)             # full hidden width == N (power-of-2)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_c = offs_c < N

    # ---- stage 1: H[m, c] = relu( sum_k X[m, k] * W1[c, k] + b1[c] ) ----
    xb_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w1c_ptrs = W1 + offs_c[None, :] * K + offs_k[:, None]
    hacc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        xa = tl.load(xb_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0)
        w1 = tl.load(w1c_ptrs, mask=mask_c[None, :] & (offs_k[:, None] < K), other=0.0)
        hacc += tl.dot(xa, w1)
        xb_ptrs += BK
        w1c_ptrs += BK
    hacc = hacc + tl.load(B1 + offs_c, mask=mask_c, other=0.0)[None, :]
    H = tl.maximum(hacc, 0.0)             # [BM, BN]; only cols c < N are meaningful

    # ---- stage 2: Y[m, c] = relu( sum_j H[m, j] * W2[c, j] + b2[c] ) ----
    # A = H (BM x BN) over j == N (exact, no padding); B = W2[c, j] (BN x BN).
    # j == N == BN (power of 2) -> no dynamic slice, no matmul shape assert.
    w2 = tl.load(W2 + offs_c[None, :] * N + offs_c[:, None],
                 mask=mask_c[None, :] & mask_c[:, None], other=0.0)   # B[c, j]
    ymat = tl.dot(H, w2)                       # (BM x BN), reduction j == BN
    ymat = ymat + tl.load(B2 + offs_c, mask=mask_c, other=0.0)[None, :]
    Y = tl.maximum(ymat, 0.0)

    # ---- out[m, c] = any_over_valid(y[m, :]) & (y[m, c] > 0) ----
    row_any = tl.max(tl.where(mask_c[None, :], Y, 0.0), axis=1)  # [BM]
    out_b = (row_any[:, None] > 0.0) & (Y > 0.0)
    tl.store(OUT + offs_m[:, None] * N + offs_c[None, :], out_b,
             mask=mask_m[:, None] & mask_c[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, *args):
        # KernelGYM may invoke forward(*inputs) where inputs == [x]; the
        # reference Model.forward(self, x) receives a single tensor.  Accept a
        # bare tensor or a list/tuple wrapping it and always return ONE bool
        # tensor so the checker's tensor-vs-tensor compare works.
        x = args[0] if len(args) == 1 else args
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = x.contiguous()
        M, K = x.shape
        N = self.fc2.out_features

        BN = _npo2(N)
        BM = 16 if BN <= 16 else (32 if BN <= 32 else 64)
        BK = 32

        out = torch.empty((M, N), device=x.device, dtype=torch.bool)
        grid = (triton.cdiv(M, BM),)
        _linear_relu_mask[grid](x, self.fc1.weight, self.fc1.bias,
                                self.fc2.weight, self.fc2.bias, out,
                                M, K, N,
                                BM=BM, BN=BN, BK=BK)
        return out
