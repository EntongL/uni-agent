import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# --------------------------- GEMM kernel: C = A @ B + bias (fp32 acc, fp32 out) ---------------------------
# A: [M, K] fp32 (row-major), B: [K, N] fp32 (row-major, = weight.t().contiguous())
# C: [M, N] fp32
@triton.jit
def _gemm_bias(
    A, B, C, Bias,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = A + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = B + rk[:, None] * stride_bk + rn[None, :] * stride_bn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    bias = tl.load(Bias + rn)
    acc += bias[None, :]
    c_ptrs = C + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.store(c_ptrs, acc)


# --------------------------- Activation kernel: out = relu(gelu(x)) ---------------------------
# tanh-approximation GELU then ReLU, computed in fp32.
# x <= 0 => gelu(x) <= 0 => relu => 0.  x > 0 => gelu(x) in (0, x) => relu keeps it.
@triton.jit
def _act_relu_gelu(X, Y, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    c1 = 0.7978845608028654
    c2 = 0.04471499981385634
    inner = c1 * (x + c2 * x * x * x)
    t = tl.math.tanh(inner)
    g = x * 0.5 * (1.0 + t)
    out = tl.maximum(g, 0.0)  # relu
    tl.store(Y + offs, out.to(Y.dtype.element_ty), mask=mask)


# --------------------------- ModelNew ---------------------------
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

        wt = w.t().contiguous()  # [K, N] fp32

        C = torch.empty((M, N), device=dev, dtype=out_dtype)
        act = torch.empty((M, N), device=dev, dtype=out_dtype)

        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _gemm_bias[grid](
            x2, wt, C, b,
            M, N, K,
            x2.stride(0), x2.stride(1),
            wt.stride(0), wt.stride(1),
            C.stride(0), C.stride(1),
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )

        numel = M * N
        BLOCK = 1024
        grid2 = (triton.cdiv(numel, BLOCK),)
        _act_relu_gelu[grid2](C, act, numel, BLOCK=BLOCK)

        return act.reshape(*x.shape[:-1], N)


# --------------------------- Entry helpers matching reference ---------------------------
class Model(ModelNew):
    pass


batch_size = 64
in_features = 1024
out_features = 512


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features]
