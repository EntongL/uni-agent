import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(m_ptr, w_ptr, bias_ptr, out_ptr,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Compute out[m, n] = sum_k m[m, k] * w[n, k] + bias[n].

    ``w`` is the ``nn.Linear`` weight [N, K]; ``F.linear(x, w, b)`` equals
    ``x @ w.T + b``.  ``m`` is the float-converted logical-or mask [M, K]
    (values exactly 0.0 or 1.0) computed in torch, so this kernel only performs
    the matrix product and bias add in Triton.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    rm_mask = rm < M
    rn_mask = rn < N

    # m[m, k] is row-major [M, K] -> m + rm * K + rk.
    m_ptrs = m_ptr + rm[:, None] * K + rk[None, :]
    # w[n, k] is row-major [N, K] -> w + rn * K + rk.  We load w as (BK, BN)
    # so that tl.dot(m(BM,BK), w(BK,BN)) == (BM, BN) == m @ w.T tile.
    w_ptrs = w_ptr + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        mv = tl.load(m_ptrs, mask=rm_mask[:, None], other=0.0)   # (BM, BK)
        wv = tl.load(w_ptrs, mask=rn_mask[None, :], other=0.0)  # (BK, BN)
        acc = tl.dot(mv, wv, acc)
        m_ptrs += BK
        w_ptrs += BK

    # bias[n] = (linear.bias + self.bias)[n]; added once per output column.
    bv = tl.load(bias_ptr + rn, mask=rn_mask, other=0.0)        # (BN,)
    acc = acc + bv[None, :]

    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc, mask=rm_mask[:, None] & rn_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        B, I = x.shape
        w = self.linear.weight          # [O, I] fp32
        b = self.linear.bias            # [O]
        bias = self.bias                # [O]
        O = w.shape[0]

        # Exact torch predicate: m = logical_or(x > 0, x < 1).float().
        # torch bool comparisons + logical_or + float() are bit-exact, so this
        # mask matches the reference's logical_or result to the last bit.
        m = (torch.logical_or(x > 0, x < 1)).float()            # [B, I] 0.0/1.0

        # Constant bias vector = linear.bias + self.bias (matches reference add).
        cb = (b + bias).contiguous()                            # [O]

        out = torch.empty((B, O), device=x.device, dtype=torch.float32)

        BM = min(64, B)
        BN = min(64, O)
        BK = min(32, I)
        grid = (triton.cdiv(B, BM), triton.cdiv(O, BN))
        _gemm_kernel[grid](m, w, cb, out, B, O, I, BM=BM, BN=BN, BK=BK)
        return out
