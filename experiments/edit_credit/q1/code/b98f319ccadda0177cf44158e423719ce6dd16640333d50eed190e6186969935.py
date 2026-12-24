import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Single fused kernel, one launch: out = relu(gelu(A @ B + bias)).
# A: [M, K] fp32 row-major contiguous (activation).
# B: [K, N] fp32 row-major contiguous (= weight.t().contiguous(); weight is [N, K]).
# Bias: [N] fp32.  Y: [M, N] fp32.
# Proven tl.dot dataflow: dot(A_tile[BM,BK], B_tile[K,BN]). No tl.trans of a loaded weight tile.
# tanh-approx GELU then ReLU, fp32 accumulator throughout.
@triton.jit
def _fused_linear_gelu_relu(
    A, B, Y, Bias,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_ym, stride_yn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mask_m = rm < M

    a_ptrs = A + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = B + rk[:, None] * stride_bk + rn[None, :] * stride_bn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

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

        x2 = x.reshape(-1, x.shape[-1]).to(out_dtype).contiguous()  # [M, K]
        M, K = x2.shape
        N = w.shape[0]
        wt = w.t().contiguous()         # [K, N] contiguous (one weight-only host copy)

        Y = torch.empty((M, N), device=dev, dtype=out_dtype)

        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_gelu_relu[grid](
            x2, wt, Y, b,
            M, N, K,
            x2.stride(0), x2.stride(1),
            wt.stride(0), wt.stride(1),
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
