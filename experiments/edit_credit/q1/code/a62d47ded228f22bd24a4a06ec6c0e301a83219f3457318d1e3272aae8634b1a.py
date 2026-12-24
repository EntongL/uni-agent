import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_int(z, e):
    if e == 0:
        return z
    elif e == 1:
        return z
    elif e == 2:
        return z * z
    elif e == 3:
        return z * z * z
    elif e == 4:
        z2 = z * z
        return z2 * z2
    elif e == 5:
        z2 = z * z
        return z2 * z2 * z
    elif e == 6:
        z2 = z * z
        return z2 * z2 * z2
    else:
        z2 = z * z
        z4 = z2 * z2
        return z4 * z2 * z


@triton.jit
def _linear_tanh_pow_kernel(
    X, W, B, Y,
    M, N, K,
    exponent,
    E,
    IS_INT,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    z = acc + bias[None, :]
    z = tl.math.tanh(z)
    if IS_INT:
        z = _pow_int(z, E)
    else:
        # z = z ** exponent, evaluated in fp32 via exp(x*ln(z)) to avoid
        # fp64 promotion of z and an exact-log2 base-2 pow path.
        z = tl.exp(z * tl.log(z))

    out_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    mask_m = (offs_m < M)[:, None]
    mask_n = (offs_n < N)[None, :]
    tl.store(out_ptrs, z.to(Y.dtype.element_ty), mask=mask_m & mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.exponent = exponent
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        x = x.contiguous()
        K = x.shape[-1]
        M = x.numel() // K
        N = self._out_features
        exponent = self.exponent

        try:
            e_int = int(exponent)
            is_int = (float(e_int) == float(exponent)) and 0 <= e_int <= 7
        except (TypeError, ValueError):
            e_int = 0
            is_int = False

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_pow_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            exponent,
            e_int,
            is_int,
            BM=BM, BN=BN, BK=BK,
        )
        return out.reshape(x.shape[:-1] + (N,))
