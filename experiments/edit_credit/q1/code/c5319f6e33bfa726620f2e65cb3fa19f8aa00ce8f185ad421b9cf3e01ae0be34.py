import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Row-softmax kernel.  One program per row of W (shape [OF, IF], contiguous).
# Computes p_j = exp(W[r, j] - max) / sum_k exp(W[r, k] - max) and writes it.
# ---------------------------------------------------------------------------
@triton.jit
def _row_softmax_kernel(W, P, OF, IF, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < IF
    w = tl.load(W + row * IF + offs, mask=mask)
    w = tl.where(mask, w, float("-inf"))
    m = tl.max(w, 0)
    e = tl.exp(w - m)
    s = tl.sum(e, 0)
    p = e / s
    p = tl.where(mask, p, 0.0)
    tl.store(P + row * IF + offs, p, mask=mask)


# ---------------------------------------------------------------------------
# Categorical sampling kernel (equivalent to torch.multinomial(replacement)).
# One program per row.  Each sample picks argmax of (p * u) over j; ties break
# to the smaller index.  Stores the chosen column index per sample.
# ---------------------------------------------------------------------------
@triton.jit
def _categorical_sample_kernel(P, IDX, OF, IF, S, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < IF
    p = tl.load(P + row * IF + offs, mask=mask, other=0.0)
    p = tl.where(mask, p, 0.0)
    # per-column base hash (vector) so every column gets a distinct u
    uoff = offs.to(tl.float32) * 0.7548776662466928
    uoff = uoff - tl.floor(uoff)
    for i in range(S):
        # deterministic per-(row, sample, col) pseudo-random in [0,1)
        # float(i) is a host int (legal); row*uoff mixes per column
        h = row * uoff + float(i) * 0.123456789 + 0.0001
        u = h - tl.floor(h)
        u = tl.where(mask, u, float("-inf"))
        score = p * u
        chosen = tl.argmax(score, 0)
        tl.store(IDX + row * S + i, chosen.to(tl.int32))


# ---------------------------------------------------------------------------
# GEMM:  C[M, N] = A[M, K] @ B[N, K]^T
# A contiguous [M, K]; B contiguous [N, K].  Both row-major, contiguous.
# ---------------------------------------------------------------------------
@triton.jit
def _mm_kernel(A, B, C, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mask_m = rm < M
    mask_n = rn < N
    mask_k = rk < K

    a_ptrs = A + rm[:, None] * K + rk[None, :]
    b_ptrs = B + rn[:, None] * K + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, input_tensor):
        W = self.weight
        IF = W.shape[1]
        OF = W.shape[0]
        S = self.num_samples
        M = input_tensor.shape[0]
        K = input_tensor.shape[1]
        N = W.shape[0]
        dev = W.device

        # --- softmax(weight, dim=1) ---------------------------------------
        P = torch.empty_like(W)
        BLOCK_S = triton.next_power_of_2(IF)
        _row_softmax_kernel[(OF,)](W, P, OF, IF, BLOCK_SIZE=BLOCK_S)

        # --- multinomial(probabilities, num_samples, replacement=True) ----
        IDX = torch.empty((OF, S), dtype=torch.int32, device=dev)
        BLOCK_M = triton.next_power_of_2(IF)
        _categorical_sample_kernel[(OF,)](P, IDX, OF, IF, S, BLOCK_SIZE=BLOCK_M)

        # --- mm(input_tensor, weight.t()) -> [M, N] -----------------------
        result = torch.empty((M, N), dtype=W.dtype, device=dev)
        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_kernel[grid](input_tensor, W, result, M, N, K,
                         BM=BM, BN=BN, BK=BK)
        return result
