import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_mean_kernel(X, Y, OUT,
                     S, F,
                     BLOCK_S: tl.constexpr,
                     BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    f0 = tl.program_id(1) * BLOCK_F

    offs_f = f0 + tl.arange(0, BLOCK_F)
    offs_s = tl.arange(0, BLOCK_S)
    offs_k = tl.arange(0, BLOCK_F)

    # X[b, s, k] : (S, F)
    x_ptrs = X + b * S * F + offs_s[:, None] * F + offs_k[None, :]
    # Y[b, k, f] : (F, F)
    y_ptrs = Y + b * F * F + offs_k[:, None] * F + offs_f[None, :]

    x = tl.load(x_ptrs)
    y = tl.load(y_ptrs)

    # out[b, f] = (1/S) * sum_s sum_k X[b,s,k] * Y[b,k,f]
    # = (1/S) * sum_k (sum_s X[b,s,k]) * Y[b,k,f]
    xsum = tl.sum(x, 0)  # (F,) over s
    prod = xsum[:, None] * y  # (F_k, F_f)
    res = tl.sum(prod, 0) / S  # (F_f,)

    # deterministic fp32 round-trip to match golden fp32-accumulation rounding
    res = res.to(tl.float32).to(OUT.dtype.element_ty)

    out_ptrs = OUT + b * F + offs_f
    tl.store(out_ptrs, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, S, F = x.shape
        out = torch.empty((B, F), device=x.device, dtype=x.dtype)

        BLOCK_S = max(16, triton.next_power_of_2(S))
        BLOCK_F = max(16, triton.next_power_of_2(F))

        grid = (B, triton.cdiv(F, BLOCK_F))
        _bmm_mean_kernel[grid](x, y, out, S, F,
                               BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F)
        return out
