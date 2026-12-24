import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_mean_kernel(X, Y, OUT,
                     S, F,
                     BLOCK_S: tl.constexpr,
                     BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    s0 = tl.program_id(1) * BLOCK_S
    f0 = tl.program_id(2) * BLOCK_F

    offs_s = s0 + tl.arange(0, BLOCK_S)
    offs_f = f0 + tl.arange(0, BLOCK_F)
    offs_k = tl.arange(0, BLOCK_F)

    # X[b, s, k] : (S, F)
    x_ptrs = X + b * S * F + offs_s[:, None] * F + offs_k[None, :]
    # Y[b, k, f] : (F, F)
    y_ptrs = Y + b * F * F + offs_k[:, None] * F + offs_f[None, :]

    x = tl.load(x_ptrs)
    y = tl.load(y_ptrs)

    # out[b, s, f] = sum_k X[b,s,k] * Y[b,k,f]
    prod = x[:, :, None] * y[None, :, :]  # (S, F_k, F_f)
    res = tl.sum(prod, 1)  # (S, F_f)

    out_ptrs = OUT + b * S * F + offs_s[:, None] * F + offs_f[None, :]
    tl.store(out_ptrs, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, S, F = x.shape
        out = torch.empty((B, S, F), device=x.device, dtype=x.dtype)

        BLOCK_S = max(16, triton.next_power_of_2(S))
        BLOCK_F = max(16, triton.next_power_of_2(F))

        grid = (B, triton.cdiv(S, BLOCK_S), triton.cdiv(F, BLOCK_F))
        _bmm_mean_kernel[grid](x, y, out, S, F,
                               BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F)
        return out
