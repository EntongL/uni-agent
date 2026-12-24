import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused Tanh -> Hardswish -> Linear  (reference: nn.Tanh, nn.Hardswish,
# nn.Linear).  Pure-Triton operator in fp16 (matches the NPU fp16 pipeline and
# the reference's fp16 output).
#
#   * _tanh_hs_kernel : tl.load / tl.store elementwise kernel fusing nn.Tanh
#     and nn.Hardswish (relu6(t+3)/6).
#   * _gemm_bias_kernel : tl.dot GEMM + bias implementing nn.Linear.  Both
#     operands (activations and weight) are fp16 so tl.dot is valid (the NPU
#     compiler rejects a mixed-dtype tl.dot); accumulation stays fp16 as on
#     the platform.
# ---------------------------------------------------------------------------
@triton.jit
def _tanh_hs_kernel(X, A, TOTAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    x = tl.load(X + offs, mask=mask).to(tl.float16)
    # nn.Tanh
    xf = x.to(tl.float32)
    e = tl.exp(xf)
    t = (e - 1.0) / (e + 1.0)
    t = t.to(tl.float16)
    # nn.Hardswish(t) = t * relu6(t + 3) / 6
    tf = t.to(tl.float32)
    r = tl.maximum(tf + 3.0, 0.0)
    r = tl.minimum(r, 6.0)
    y = (t * (r / 6.0).to(tl.float16))
    tl.store(A + offs, y, mask=mask)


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
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[None, :] & (offs_k[:, None] < K), other=0.0)
        acc = tl.dot(a, w, acc)  # both fp16
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    bias = tl.load(BIAS + offs_n)
    acc = acc + bias[None, :]
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    """Fused Tanh -> Hardswish -> Linear implemented in Triton (fp16).

    forward(x) == nn.Linear(nn.Hardswish(nn.Tanh(x))(x))  (signature/return
    match the reference).  Parameters (weight/bias) are the operator's own
    weights (fp16, matching the NPU fp16 pipeline); the whole compute runs in
    Triton (elementwise activations + GEMM) and returns an fp16 tensor.
    """

    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.weight = torch.nn.Parameter(torch.empty(in_features, in_features, dtype=torch.float16))
        self.bias = torch.nn.Parameter(torch.empty(in_features, dtype=torch.float16))
        torch.nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        fan_in = in_features
        bound = 1.0 / (fan_in ** 0.5)
        torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.weight.shape[0]
        numel = M * K

        BLOCK_EW = 1024
        a1d = torch.empty((numel,), device=x.device, dtype=torch.float16)
        _tanh_hs_kernel[(triton.cdiv(numel, BLOCK_EW),)](
            x, a1d, numel, BLOCK_SIZE=BLOCK_EW, num_warps=4,
        )
        a = a1d.view(M, K)

        out = torch.empty((M, N), device=x.device, dtype=torch.float16)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gemm_bias_kernel[grid](
            a, self.weight, self.bias, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
        )
        return out
