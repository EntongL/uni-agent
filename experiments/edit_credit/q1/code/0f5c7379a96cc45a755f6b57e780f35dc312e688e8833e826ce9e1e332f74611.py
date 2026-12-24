import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_tanh_pow_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    exponent: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W stored [N, K]; out[m,n] = sum_k x[m,k] * W[n,k]
    w_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]

    mask_m = offs_m < M

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B_ptr + offs_n)
    acc += bias[None, :]

    t = tl.math.tanh(acc)
    if exponent == 2:
        out = t * t
    elif exponent == 3:
        out = t * t * t
    else:
        mag = tl.maximum(tl.abs(t), 1e-38)
        lg = tl.math.log2(mag)
        sign = tl.where(t >= 0.0, 1.0, -1.0)
        out = tl.math.exp2(exponent * lg) * sign

    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = exponent
        # real nn.Linear => PyTorch-standard init identical to reference self.linear
        self.linear = nn.Linear(in_features, out_features)
        self.weight = self.linear.weight
        self.bias = self.linear.bias

    def forward(self, x):
        K = self.in_features
        N = self.out_features
        x2 = x.contiguous()
        M = x2.shape[0]
        out = torch.empty((M, N), dtype=x2.dtype, device=x2.device)

        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_tanh_pow_kernel[grid](
            x2, self.weight, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            exponent=self.exponent,
        )
        return out
