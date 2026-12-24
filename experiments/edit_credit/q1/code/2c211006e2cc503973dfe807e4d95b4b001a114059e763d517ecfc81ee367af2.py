import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (must be constexpr to be visible inside @jit)
_SCALE: tl.constexpr = 1.0507009873554804934193349852946
_ALPHA: tl.constexpr = 1.6732632423543772840177697514345
_BETA: tl.constexpr = 0.0


@triton.jit
def _fused_selu_linear_hardswish_kernel(X, W, Bias, Out, M, N, K,
                                        BM: tl.constexpr, BN: tl.constexpr,
                                        BK: tl.constexpr):
    # Single fused kernel: out = hardswish( linear( selu(x) ) )
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M

    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K] (torch Linear weight), so W[n, k]
    b_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        # Apply SELU elementwise on the loaded activation tile
        a = _SCALE * tl.where(a > 0.0, a, _ALPHA * tl.exp(a) - _BETA)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK

    # add bias
    bias = tl.load(Bias + offs_n)
    acc = acc + bias[None, :]

    # hard_swish: x * clamp(x/6 + 0.5, 0, 1)
    hs = tl.minimum(tl.maximum(acc * (1.0 / 6.0) + 0.5, 0.0), 1.0)
    acc = acc * hs

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        with torch.no_grad():
            bound = (1.0 / in_features) ** 0.5
            torch.nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        dev = x.device

        out = torch.empty(M, N, device=dev, dtype=x.dtype)
        BM = 32
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _fused_selu_linear_hardswish_kernel[grid](
            x, self.weight, self.bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK)
        return out
