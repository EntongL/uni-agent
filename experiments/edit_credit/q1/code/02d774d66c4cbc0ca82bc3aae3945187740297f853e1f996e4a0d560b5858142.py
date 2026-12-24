import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_bmm_kernel(X, Y, Out,
                     B, S, F, D,
                     clip_value,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # X: (B, S, F)  ->  x[b, m, k]
    x_base = X + b * S * F
    # Y: (B, F, D)  ->  y[b, k, n]
    y_base = Y + b * F * D
    # Out: (B, S, D) -> out[b, m, n]
    out_base = Out + b * S * D

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, F, BK):
        k = k0 + offs_k
        x_ptrs = x_base + offs_m[:, None] * F + k[None, :]
        y_ptrs = y_base + k[:, None] * D + offs_n[None, :]
        x = tl.load(x_ptrs)
        y = tl.load(y_ptrs)
        x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
        acc += tl.dot(x, y)

    out_ptrs = out_base + offs_m[:, None] * D + offs_n[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, clip_value, shared_dim):
        super().__init__()
        self.clip_value = clip_value
        self.shared_dim = shared_dim

    def forward(self, x, y):
        B, S, F = x.shape
        D = y.shape[2]
        out = torch.empty((B, S, D), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(S), 64)
        BN = min(triton.next_power_of_2(D), 64)
        BK = min(triton.next_power_of_2(F), 32)

        grid = (triton.cdiv(S, BM), triton.cdiv(D, BN), B)
        _clip_bmm_kernel[grid](
            x, y, out,
            B, S, F, D,
            self.clip_value,
            BM=BM, BN=BN, BK=BK,
        )
        return out
