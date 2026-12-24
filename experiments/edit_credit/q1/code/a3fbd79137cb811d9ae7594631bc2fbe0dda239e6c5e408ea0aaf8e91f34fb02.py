import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton GEMM+ReLU+add-bias tile.
#   out[m, n] = relu( sum_k in[m,k] * wt[n,k] + bias[n] )
#   when POS_OUT: pos[m, n] = (sum_k in[m,k] * wt[n,k] + bias[n]) > 0
#
# `in`  : [M, CIN]  row-major
# `wt`  : [NOUT, CIN]  row-major  (== nn.Linear weight [NOUT, CIN])
# `bias`: [NOUT]
# `out` : [M, NOUT]  row-major, element dtype `out.dtype` (relu result)
# `pos` : [M, NOUT]  bool row-major (positive pre-activation mask)
#
# Rank discipline (crux of the prior [1,BN] vs [BN] broadcast error): the 2-D
# pointer offsets use only `rm[:, None]` / `rn[None, :]` / `rk[None, :]`.  The
# 1-D bias mask is built from a FRESH `tl.arange` (no `[:, None]`, which Triton
# collapses to 1-D when multiplied by a scalar index) so `bias` is rank-1
# [NOUT].  `bias` is then added with an explicit `[:, None]` over the BM rows
# -> a rank-2 [BM, BN] addition with no [1, BN] vs [BN] ambiguity.
#
# The fp32 `acc` equals the fp32 pre-activation.  relu(fp32) cast to the
# element dtype is exactly the reference linear-relu element value.  For the
# (x>0) predicate we keep the fp32 pre-activation: for any fp16/bf16 element
# t,  relu(t) > 0  <=>  fp32_pre > 0  (no negative zero; an exactly-negative
# fp32 pre-activation casts relu to 0.0, never a negative subnormal).
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_relu(
    in_ptr, wt_ptr, bias_ptr, out_ptr, pos_ptr,
    M, CIN, NOUT,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    POS_OUT: tl.constexpr,
):
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    rm = offs_m
    rn = offs_n
    rnk1 = tl.arange(0, BN)

    mask2d = (rm[:, None] < M) & (rn[None, :] < NOUT)
    bias_mask = rnk1 < NOUT

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, CIN, BK):
        rk = k + offs_k
        mask_k = rk[None, :] < CIN
        a = tl.load(in_ptr + rm[:, None] * CIN + rk[None, :],
                    mask=mask2d & mask_k, other=0.0)
        b = tl.load(wt_ptr + rn[:, None] * CIN + rk[None, :],
                    mask=mask2d & mask_k, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)

    bias = tl.load(bias_ptr + rnk1, mask=bias_mask, other=0.0)
    bias = bias[:, None]
    acc += bias

    pre = acc
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + rm[:, None] * NOUT + rn[None, :],
             acc.to(out_ptr.dtype.element_ty), mask=mask2d)
    if POS_OUT:
        pos_val = pre > 0.0
        tl.store(pos_ptr + rm[:, None] * NOUT + rn[None, :], pos_val, mask=mask2d)


# ---------------------------------------------------------------------------
# out[m, n] = any(m) & pos[m, n]
#   any(m) = OR over j of pos[m, j]   (pos is exactly x2[m, j] > 0)
# `pos` : [M, NOUT] bool row-major   `out` : [M, NOUT] bool row-major
# ---------------------------------------------------------------------------
@triton.jit
def _row_any_and(
    pos_ptr, out_ptr,
    M, NOUT,
    BM: tl.constexpr, BN: tl.constexpr,
):
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    rm = offs_m
    rn = offs_n
    mask = (rm[:, None] < M) & (rn[None, :] < NOUT)
    pos = tl.load(pos_ptr + rm[:, None] * NOUT + rn[None, :], mask=mask, other=False)
    row_any = tl.max(pos.to(tl.int32), 1) > 0
    res = row_any[:, None] & pos
    tl.store(out_ptr + rm[:, None] * NOUT + rn[None, :], res, mask=mask)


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
        x2r = torch.empty((M, N), dtype=x2.dtype, device=dev)
        pos2 = torch.empty((M, N), dtype=torch.bool, device=dev)
        out = torch.empty((M, N), dtype=torch.bool, device=dev)

        _gemm_relu[(M // BM, N // BN)](
            x2, w1, b1, x1, pos2,
            M, K, N,
            BM=BM, BN=BN, BK=BK,
            POS_OUT=False,
        )
        _gemm_relu[(M // BM, N // BN)](
            x1, w2, b2, x2r, pos2,
            M, N, N,
            BM=BM, BN=BN, BK=BK,
            POS_OUT=True,
        )
        _row_any_and[(M // BM, N // BN)](
            pos2, out,
            M, N,
            BM=BM, BN=BN,
        )
        return out
