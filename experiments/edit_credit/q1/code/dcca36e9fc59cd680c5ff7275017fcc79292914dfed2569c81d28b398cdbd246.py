import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, B, N, BLOCK_B: tl.constexpr, BLOCK_N: tl.constexpr):
    # Stable ascending argsort along the LAST (contiguous) axis, then sin.
    # rank[i] = #{ j : x[i] < x[j] or (x[i] == x[j] and i < j) }; out[i] = sin(rank[i]).
    # Uses tl.stride so it is correct for non-contiguous row strides as well.
    s0 = tl.stride(X, 0)
    s1 = tl.stride(X, 1)
    t0 = tl.stride(OUT, 0)
    t1 = tl.stride(OUT, 1)

    offs_b = tl.arange(0, BLOCK_B)
    offs_n = tl.arange(0, BLOCK_N)
    xb = tl.load(X + offs_b[:, None] * s0 + offs_n[None, :] * s1)  # [B, N]

    xf = xb.to(tl.float32)             # [B, N]
    pos = offs_n.to(tl.float32)        # [N]

    rank = tl.zeros((BLOCK_B, BLOCK_N), tl.int32)
    for j in range(0, BLOCK_N):
        xj = tl.where(offs_n[None, :] == j, xf, 0.0)      # [B, N]
        pj = tl.where(offs_n[None, :] == j, pos[None, :], 0.0)
        lt = xf < xj                                  # [B, N]
        eq = (xf == xj) & (pos[None, :] < pj)         # [B, N]
        rank = rank + (lt | eq).to(tl.int32)          # [B, N]

    out = tl.sin(rank.to(tl.float32))
    tl.store(OUT + offs_b[:, None] * t0 + offs_n[None, :] * t1, out.to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_B = triton.next_power_of_2(B)
        BLOCK_N = triton.next_power_of_2(N)
        _argsort_sin_kernel[(1,)](x, out, B, N, BLOCK_B=BLOCK_B, BLOCK_N=BLOCK_N)
        return out
