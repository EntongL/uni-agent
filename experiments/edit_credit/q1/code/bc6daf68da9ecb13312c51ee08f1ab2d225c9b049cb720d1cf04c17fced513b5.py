import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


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
            x = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            # SELU elementwise
            s = tl.where(x < 0, ALPHA * tl.exp(x) - ALPHA, x)
            s = SCALE * s
            w = tl.load(
                w_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(s, tl.trans(w))

        bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

        # hard_swish = x * hardsigmoid(x); hardsigmoid = clamp(x/6 + 0.5, 0, 1)
        hs = tl.minimum(tl.maximum(acc / 6.0 + 0.5, 0.0), 1.0)
        y = acc * hs

        out = y.to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            out,
            mask=mask_m[:, None] & mask_n[None, :],
        )


def _kaiming_uniform_(tensor, a):
    # Exact replica of torch.nn.init.kaiming_uniform_ (fan_mode='fan_in').
    fan_in = tensor.numel() // tensor.size(0)
    gain = 1.0 / math.sqrt(1.0 + a * a)
    std = gain / math.sqrt(fan_in)
    bound = math.sqrt(3.0) * std
    with torch.no_grad():
        tensor.uniform_(-bound, bound)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        # Replicate nn.Linear(in_features, out_features) parameter init exactly.
        _kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            bound = (1.0 / in_features) ** 0.5
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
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
