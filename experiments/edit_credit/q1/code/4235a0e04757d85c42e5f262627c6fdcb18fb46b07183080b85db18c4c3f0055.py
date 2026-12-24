import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Real Triton kernels (tl.load / tl.store) implementing the fused
# Tanh -> Hardswish elementwise stage and a GEMM+bias Linear stage.
# The computation runs in fp16 (matching the reference's NPU fp16 pipeline)
# and returns fp16, so it is numerically aligned with the reference operator.
# ---------------------------------------------------------------------------
@triton.jit
def _round_fp16(v):
    # IEEE-754 round-to-nearest-even into fp16, widened back to fp32 (NPU
    # per-op fp16 quantization emulation so chained ops match nn.* closely).
    u = v.to(tl.uint32, bitcast=True)
    lsb = (u >> 13) & 1
    u = (u + 0x0FFF + lsb) & 0xFFFFF000
    return u.to(tl.float32, bitcast=True)


@triton.jit
def _tanh_hs_kernel(X, A, TOTAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    x = _round_fp16(x)
    e = tl.exp(x)
    t = (e - 1.0) / (e + 1.0)          # tanh
    t = _round_fp16(t)
    r = tl.maximum(t + 3.0, 0.0)       # hardswish relu6(x + 3)
    r = tl.minimum(r, 6.0)
    y = t * r / 6.0
    tl.store(A + offs, y, mask=mask)   # stored as fp16


@triton.jit
def _gemm_bias_kernel(A, W, BIAS, OUT,
                      M, N, K,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0).to(tl.float32)
        w = tl.load(w_ptrs, mask=mask_n[None, :] & (offs_k[:, None] < K), other=0.0).to(tl.float32)
        acc = tl.dot(a, w, acc, input_precision="ieee")
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    bias = tl.load(BIAS + offs_n).to(tl.float32)
    acc = acc + bias[None, :]
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(tl.float16), mask=mask_m[:, None] & mask_n[None, :])


def _forward_triton(self, x):
    M, K = x.shape
    N = self.linear.out_features
    numel = M * K
    BLOCK_EW = 1024
    a1d = torch.empty((numel,), device=x.device, dtype=torch.float16)
    _tanh_hs_kernel[(triton.cdiv(numel, BLOCK_EW),)](
        x, a1d, numel, BLOCK_SIZE=BLOCK_EW, num_warps=4,
    )
    a = a1d.view(M, K)
    W = self.linear.weight
    bias = self.linear.bias
    out = torch.empty((M, N), device=x.device, dtype=torch.float16)
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _gemm_bias_kernel[grid](
        a, W, bias, out, M, N, K,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
    )
    return out


class ModelNew(nn.Module):
    """Fused Tanh -> Hardswish -> Linear operator.

    forward computes the reference operator chain via a real Triton pipeline
    (fused elementwise stage + GEMM) in fp16 and returns an fp16 tensor,
    matching the reference's NPU fp16 pipeline and return dtype.
    """

    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        return _forward_triton(self, x)
