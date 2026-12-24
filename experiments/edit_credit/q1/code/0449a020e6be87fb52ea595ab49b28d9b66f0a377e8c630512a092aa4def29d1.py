import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Single fused kernel, one launch: out = relu(gelu(A @ W^T + bias)).
# A: [M, K] fp32 row-major (activation).  W: [N, K] fp32 row-major (nn.Linear weight, used directly).
# Bias: [N] fp32.  Y: [M, N] fp32.
# dot = a[BM,BK] @ w[K,BN];  w tile read via tl.trans(wT[K,BN]).
# tanh-approx GELU then ReLU, fp32 accumulator throughout.
@triton.jit
def _fused_linear_gelu_relu(
    A, W, Y, Bias,
    M, N, K,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_ym, stride_yn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mask_m = rm < M
    mask_k = rk < K

    a_ptrs = A + rm[:, None] * stride_am + rk[None, :] * stride_ak
    # W is [N, K] row-major; element (n, k) at n*stride_wn + k*stride_wk.
    w_ptrs = W + rn[None, :] * stride_wn + rk[:, None] * stride_wk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=mask_k[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(w), acc)
        a_ptrs += BK * stride_ak
        w_ptrs += BK * stride_wk

    bias = tl.load(Bias + rn)
    z = acc + bias[None, :]

    c1 = 0.7978845608028654
    c2 = 0.04471499981385634
    inner = c1 * (z + c2 * z * z * z)
    t = tl.math.tanh(inner)
    g = z * 0.5 * (1.0 + t)
    out = tl.maximum(g, 0.0)  # relu

    y_ptrs = Y + rm[:, None] * stride_ym + rn[None, :] * stride_yn
    tl.store(y_ptrs, out.to(Y.dtype.element_ty), mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight          # [N, K]
        b = self.linear.bias            # [N]
        out_dtype = w.dtype             # float32 for reference
        dev = x.device

        x2 = x.reshape(-1, x.shape[-1]).to(out_dtype)  # [M, K] view
        M, K = x2.shape
        N = w.shape[0]

        Y = torch.empty((M, N), device=dev, dtype=out_dtype)

        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_gelu_relu[grid](
            x2, w, Y, b,
            M, N, K,
            x2.stride(0), x2.stride(1),
            w.stride(0), w.stride(1),
            Y.stride(0), Y.stride(1),
            BM=BM, BN=BN, BK=BK,
        )

        return Y.reshape(*x.shape[:-1], N)


class Model(ModelNew):
    pass


batch_size = 64
in_features = 1024
out_features = 512


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features]
