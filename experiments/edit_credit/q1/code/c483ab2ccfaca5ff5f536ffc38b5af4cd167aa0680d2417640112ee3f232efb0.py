import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_add_silu_kernel(
    X, W, LB, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        x_tile = tl.load(x_ptrs)
        w_tile = tl.load(w_ptrs)
        acc += tl.dot(x_tile, tl.trans(w_tile))
        x_ptrs += BK
        w_ptrs += BK

    lb = tl.load(LB + offs_n)
    b = tl.load(B + offs_n)
    acc += (lb + b)[None, :]

    # silu(z) = z * sigmoid(z)
    z = acc
    s = tl.sigmoid(z)
    res = z * s

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        lb = self.linear.bias.contiguous()
        b = self.bias.contiguous()
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_add_silu_kernel[grid](x, w, lb, b, out, M, N, K,
                                      BM=BM, BN=BN, BK=BK)
        return out
