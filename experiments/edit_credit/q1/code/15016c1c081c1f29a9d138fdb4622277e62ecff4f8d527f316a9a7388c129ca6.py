import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (matching torch.nn.SELU / nn.functional.selu)
ALPHA: tl.constexpr = 1.6732632423543772
SCALE: tl.constexpr = 1.0507009873554805


@triton.jit
def _fused_selu_linear_hswish(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    M,
    K,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Fused: out = hard_swish( SELU(x) @ W^T + b )
    # x: (M, K), W: (N, K), b: (N,), out: (M, N)
    # SELU(z) = scale * (alpha * exp(z) - alpha) if z < 0 else scale * z
    # hardsigmoid(x) = clamp(x/6 + 0.5, 0, 1); hard_swish(x) = x * hardsigmoid(x)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_n = tl.cdiv(N, BN)

    for tile in range(pid, M * num_n, npg):
        pid_m = tile // num_n
        pid_n = tile % num_n

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < K
            # x tile: (BM, BK)
            x = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            # SELU elementwise
            s = tl.where(x < 0, ALPHA * tl.exp(x) - ALPHA, x)
            s = SCALE * s
            # w tile: (BN, BK); out[m,n] = sum_k s[m,k]*W[n,k]
            w = tl.load(
                w_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(s, tl.trans(w))

        # bias
        bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

        # hard_swish
        hs = tl.minimum(tl.maximum(acc / 6.0 + 0.5, 0.0), 1.0)
        y = acc * hs

        out = y.to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            out,
            mask=mask_m[:, None] & mask_n[None, :],
        )


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Replicate nn.Linear parameter initialisation (kaiming uniform).
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.float32))
        k = 1.0 / (in_features ** 0.5)
        torch.nn.init.uniform_(self.weight, -k, k)
        torch.nn.init.uniform_(self.bias, -k, k)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M == 0 or N == 0 or K == 0:
            return out
        BM = 32
        BN = 32
        BK = 32
        grid = (256,)
        _fused_selu_linear_hswish[grid](
            x,
            self.weight,
            self.bias,
            out,
            M,
            K,
            N,
            BM=BM,
            BN=BN,
            BK=BK,
        )
        return out
