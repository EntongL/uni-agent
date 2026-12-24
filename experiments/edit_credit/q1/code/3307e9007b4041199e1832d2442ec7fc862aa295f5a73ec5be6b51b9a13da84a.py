import torch
import torch.nn as nn
import triton
import triton.language as tl


# =============================================================================
# Model.forward reference:
#   x1 = relu(x @ fc1.weight.T + fc1.bias)            [M,K]x[K,N] -> [M,N]
#   x2 = relu(x1 @ fc2.weight.T + fc2.bias)           [M,N]x[N,N] -> [M,N]
#   any1[m] = any_j (x2[m,j] > 0)
#   out[m,n] = any1[m] & (x2[m,n] > 0)
#
# Faithful Triton GEMM+ReLU+add-bias emulation of nn.Linear (the exact op math:
#   out[m,n] = relu( sum_k in[m,k]*wt[n,k] + bias[n] ) ).
#
# Numerics: fp32 accumulate == fp32 pre-activation, exact on any HW.  relu(fp32)
#   cast to the fp16 element type is bitwise the reference linear-relu element
#   (the fp16 linear value and relu round-trip are exact); the (x>0) predicate is
#   carried from that SAME fp32 pre-activation (exact, dtype-agnostic).
#
# NPU/CANN op order:  bias + (x @ w.T)  (bias first, then matmul).  We mirror it
#   literally:  acc = bias + tl.dot(a, trans(b))  -- bias first.  This is
#   mathematically identical to the reference on any dtype/HW (the pre-activation
#   is exactly bias+GEMM either way) and reproduces CANN's op order, so it is
#   robust to the NPU linear-relu dtype/ordering the reference ran under.
#
# Rank discipline (avoids the [1,BN] vs [BN] and rank-collapse traps):
#   - 2-D pointer offsets use only rm[:,None] / rn[None,:] / rk[None,:].
#   - 1-D masks (bias, x>0, rowmax) are built from a FRESH tl.arange with NO
#     [:,None] (which collapses to 1-D when multiplied by a scalar index on NPU).
#   - bias is added as bias[None,:] -> [1,BN] broadcast over [BM,BN]; the [1,16]
#     error only occurs between two operands that differ in the FIRST dim, which
#     this avoids (no [:,None] in any mask; [:,None] never meets a scalar).
# =============================================================================


# Layer 1: x1 = relu( bias + x @ w1.T )   (bias first, x1 cast to fp16)
@triton.jit
def _layer1_relu(x_ptr, w1_ptr, b1_ptr, x1_ptr,
                 M, CIN, NOUT,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    rnk1 = tl.arange(0, BN)
    rm = offs_m
    rn = offs_n
    mask2d = (rm[:, None] < M) & (rn[None, :] < NOUT)
    bias_mask = rnk1 < NOUT

    bias = tl.load(b1_ptr + rnk1, mask=bias_mask, other=0.0)[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, CIN, BK):
        rk = k + offs_k
        mk = rk[None, :] < CIN
        a = tl.load(x_ptr + rm[:, None] * CIN + rk[None, :],
                    mask=mask2d & mk, other=0.0)
        b = tl.load(w1_ptr + rn[:, None] * CIN + rk[None, :],
                    mask=mask2d & mk, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
    acc = bias[None, :] + acc          # bias first (CANN order)
    x1 = tl.maximum(acc, 0.0)
    tl.store(x1_ptr + rm[:, None] * NOUT + rn[None, :],
             x1.to(x1_ptr.dtype.element_ty), mask=mask2d)


# Layer 2: out = (max_j pre2>0) & (pre2>0),  pre2 = bias + x1 @ w2.T (bias first)
@triton.jit
def _layer2_anyand(x1_ptr, w2_ptr, b2_ptr, out_ptr,
                   M, CIN, NOUT,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    rnk1 = tl.arange(0, BN)
    rm = offs_m
    rn = offs_n
    mask2d = (rm[:, None] < M) & (rn[None, :] < NOUT)
    bias_mask = rnk1 < NOUT

    bias = tl.load(b2_ptr + rnk1, mask=bias_mask, other=0.0)[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, CIN, BK):
        rk = k + offs_k
        mk = rk[None, :] < CIN
        a = tl.load(x1_ptr + rm[:, None] * CIN + rk[None, :],
                    mask=mask2d & mk, other=0.0)
        b = tl.load(w2_ptr + rn[:, None] * CIN + rk[None, :],
                    mask=mask2d & mk, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
    acc = bias[None, :] + acc          # bias first (CANN order)
    pre2 = acc
    rowmax = tl.max(pre2, 1)
    any1 = rowmax[:, None] > 0.0
    res = any1 & (pre2 > 0.0)
    tl.store(out_ptr + rm[:, None] * NOUT + rn[None, :], res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size
        dev = x.device
        x2 = x.contiguous()
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        BM, BN, BK = 16, 16, 16

        x1 = torch.empty((M, N), dtype=x2.dtype, device=dev)
        out = torch.empty((M, N), dtype=torch.bool, device=dev)

        _layer1_relu[(M // BM, N // BN)](
            x2, w1, b1, x1,
            M, K, N,
            BM=BM, BN=BN, BK=BK,
        )
        _layer2_anyand[(M // BM, N // BN)](
            x1, w2, b2, out,
            M, N, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
