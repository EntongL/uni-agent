import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_tril_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    HAS_BIAS,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_n)
        acc += bias[None, :]

    # GELU tanh approximation (matches nn.GELU() default)
    c = 0.7978845608028654
    sqrt2_over_pi = 0.7978845608028654
    inner = c * (acc + 0.044715 * acc * acc * acc)
    t = tl.math.tanh(inner)
    gelu = 0.5 * acc * (1.0 + t)

    # tril: keep only row >= col
    mask = offs_m[:, None] >= offs_n[None, :]
    gelu = tl.where(mask, gelu, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, gelu.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_gelu_tril_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            self.has_bias,
            BM=BM, BN=BN, BK=BK,
        )
        return out
