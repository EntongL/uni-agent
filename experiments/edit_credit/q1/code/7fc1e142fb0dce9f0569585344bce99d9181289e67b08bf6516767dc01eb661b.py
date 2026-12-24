import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_mean_kernel(X, Y, OUT,
                      B, S, F,
                      BLOCK_S: tl.constexpr,
                      BLOCK_F: tl.constexpr,
                      BLOCK_K: tl.constexpr):
    b = tl.program_id(0)
    # each program handles a tile of features (F) for one batch
    offs_f = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)

    xb_base = X + b * S * F
    yb_base = Y + b * F * F

    acc = tl.zeros((BLOCK_F,), dtype=X.dtype.element_ty)
    for s in tl.range(0, S):
        # x[b, s, :] shape (F,)
        # y[b, :, f] for f in offs_f -> shape (BLOCK_F, K)
        # out_f = sum_k x[b,s,k] * y[b,k,f]
        # We loop over k in blocks.
        for k0 in tl.range(0, F, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            xk = tl.load(xb_base + s * F + offs_k)  # (BLOCK_K,)
            # y[b, k, f] -> index k*F + f
            ytile = tl.load(yb_base + offs_k[:, None] * F + offs_f[None, :])  # (BLOCK_K, BLOCK_F)
            part = tl.sum(xk[:, None] * ytile, axis=0)  # (BLOCK_F,)
            acc += part
    acc = acc / S
    out_base = OUT + b * F
    tl.store(out_base + offs_f, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, S, F = x.shape
        out = torch.empty((B, F), device=x.device, dtype=x.dtype)
        BLOCK_F = triton.next_power_of_2(F)
        BLOCK_K = min(triton.next_power_of_2(F), 32)
        grid = (B, triton.cdiv(F, BLOCK_F))
        _bmm_mean_kernel[grid](x, y, out, B, S, F,
                               BLOCK_S=S, BLOCK_F=BLOCK_F, BLOCK_K=BLOCK_K)
        return out
