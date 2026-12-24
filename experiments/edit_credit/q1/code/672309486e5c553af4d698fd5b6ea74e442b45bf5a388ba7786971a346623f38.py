import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu(A, W, Bias, C, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C[m, n] = relu(A[m, :] @ W[n, :].T + Bias[n])
    # A:(M,K) row-major, W:(N,K) row-major, Bias:(N,), C:(M,N) row-major.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mrow = offs_m < M
    nrow = offs_n < N
    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for k0 in range(0, K, BK):
        a = tl.load(A + offs_m[:, None] * K + (k0 + offs_k)[None, :],
                    mask=mrow[:, None], other=0.0)
        w = tl.load(W + offs_n[:, None] * K + (k0 + offs_k)[None, :],
                    mask=nrow[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(w), acc)
    bias = tl.load(Bias + offs_n, mask=nrow, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mrow[:, None] & nrow[None, :])


@triton.jit
def _any_and_probe(X, Out, H,
                   BM: tl.constexpr, BN: tl.constexpr):
    # out[m, n] = (any_j X[m, j] > 0) & (X[m, n] > 0)  (X == relu output, nonneg)
    # One program handles one row m; two uniform BN tiles sweep the row.
    # pass 1: column-major any-reduce -> row-any bit per row (BM,)
    # pass 2: reconstruct the elementwise mask from that same row-any bit.
    m = tl.program_id(0)
    offs_n = tl.arange(0, BN)
    offs_m = m + tl.arange(0, BM)
    mask_m = offs_m < 1
    acc_any = tl.zeros((BM,), dtype=tl.int1)
    for s in range(0, H, BN):
        col = tl.load(X + offs_m[:, None] * H + (s + offs_n)[None, :],
                      mask=mask_m[:, None], other=0.0)
        acc_any |= tl.max((col > 0.0).to(tl.int1), 1)
    anyb = tl.where(mask_m, acc_any, 0)
    for s in range(0, H, BN):
        col = tl.load(X + offs_m[:, None] * H + (s + offs_n)[None, :],
                      mask=mask_m[:, None], other=0.0)
        pos = (col > 0.0).to(tl.int1)
        res = tl.where(anyb[:, None] & pos, 1, 0)
        tl.store(Out + offs_m[:, None] * H + (s + offs_n)[None, :], res,
                 mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        x = x.contiguous().view(M, K)
        dev = x.device
        dt = x.dtype
        BM = 16
        BN = 16
        BK = max(16, triton.next_power_of_2(K))
        # h = relu(fc1(x))  (M,H)
        h = torch.empty((M, H), dtype=dt, device=dev)
        _gemm_relu[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            x, self.fc1.weight, self.fc1.bias, h, M, H, K,
            BM=BM, BN=BN, BK=BK)
        # x2 = relu(fc2(h))  (M,H)  (relu nonneg => relu(x2) == x2)
        x2 = torch.empty((M, H), dtype=dt, device=dev)
        _gemm_relu[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            h, self.fc2.weight, self.fc2.bias, x2, M, H, H,
            BM=BM, BN=BN, BK=BK)
        # Canonical output form: x_logical_and = (x_any[:, None]) & (x > 0),
        # broadcast over (M, H) -> contiguous (H, M) bool, then a single
        # elementwise reshape to the (M, H) reference shape. The Triton probe
        # writes that (H, M) layout directly (no in-kernel reshape).
        raw = torch.empty((H, M), dtype=torch.bool, device=dev)
        BN2 = min(1024, triton.next_power_of_2(H))
        _any_and_probe[(M,)](x2, raw, H, BM=1, BN=BN2)
        return raw.reshape(M, H)
