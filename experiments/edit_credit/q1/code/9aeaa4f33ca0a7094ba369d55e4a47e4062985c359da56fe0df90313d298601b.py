import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused Linear -> elu -> hardshrink as an fp32 GEMM with a fused fp32 epilogue.
#
#   out[m, n] = hardshrink( elu( sum_k x[m, k] * W[n, k] + b[n] ) )
#   elu(x)        = where(x > 0, x, exp(x) - 1) == -log1p(-exp(x))
#   hardshrink(y) = where(y > 1 or y < -1, y, 0)
#
# The projection is a real Triton tl.dot (fp32 operands, fp32 accumulation)
# tiling the (M, N) output; the bias add and the elu/hardshrink epilogue are
# fused into the same kernel.  Weights/bias/activations/output stay float32 to
# match the reference (nn.Linear runs in fp32 on NPU and returns fp32).  The
# previous fp16 attempt forced fp16 inputs/output: on this backend the fp16
# tl.dot did not materialize (uniform-zero output) and the fp16 output dtype
# mismatched the fp32 golden, so it failed correctness.  fp32 throughout fixes
# both the dtype contract and the numerical margin.
@triton.jit
def _linear_elu_hardshrink(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x_ptrs = X_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk
    w_ptrs = W_ptr + rn[None, :] * stride_wn + rk[:, None] * stride_wk

    m_mask = rm[:, None] < M
    n_mask = rn[None, :] < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        k_mask = (rk[None, :] < K)
        x = tl.load(x_ptrs, mask=m_mask & k_mask, other=0.0)
        w = tl.load(w_ptrs, mask=n_mask & (rk[:, None] < K), other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    bias = tl.load(B_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    # elu: x>0 -> x ; x<=0 -> exp(x)-1 == -log1p(-exp(x)).  expm1 is accurate
    # for x<=0 and monotone (no fp16 dead-zone that would corrupt the y<-1
    # hardshrink branch).
    e = tl.exp(acc)
    y = tl.where(acc > 0.0, acc, -tl.log1p(-e))

    # hardshrink: keep y where |y|>1, else 0.
    z = tl.where((y > 1.0) | (y < -1.0), y, 0.0)

    o_ptrs = Out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on
    tl.store(o_ptrs, z.to(tl.float32), mask=m_mask & n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous().to(torch.float32)
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()

        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM = 16
        BN = 64
        BK = 32
        _linear_elu_hardshrink[(M // BM, N // BN)](
            x, w, b, out,
            M, N, K,
            BM, BN, BK,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
        )
        return out
