import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     N, D,
                     BM: tl.constexpr, BD: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = pid_d * BD + tl.arange(0, BD)

    m_mask = offs_m < N
    d_mask = offs_d < D

    # x shape (N, 3, D): linear index = m*(3*D) + k*D + d, k in {0,1,2}
    base = offs_m[:, None] * (3 * D) + offs_d[None, :]
    kmask = m_mask[:, None] & d_mask[None, :]

    x0 = tl.load(x_ptr + base + 0 * D, mask=kmask, other=1.0)
    x1 = tl.load(x_ptr + base + 1 * D, mask=kmask, other=1.0)
    x2 = tl.load(x_ptr + base + 2 * D, mask=kmask, other=1.0)

    # product over the size-3 axis (torch.prod, float32)
    p = (x0 * x1) * x2  # (BM, BD) float32

    # other shape (1, D): linear index = d
    o = tl.load(other_ptr + offs_d, mask=d_mask, other=0.0)  # (BD,) float32

    # float32 -> int32 numeric truncation (matches torch .type(int64) for small
    # magnitudes; int32 value/bit pattern in low 32 bits == int64 sign-extended).
    pi = p.to(tl.int32)                 # (BM, BD)
    oi = o.to(tl.int32)                 # (BD,) -> broadcasts to (BM, BD)

    # bitwise_xor == C++ ^ ; for sign-extended small ints, int32 ^ == int64 ^ in
    # the low 32 bits, and int32->float32 == int64->float32 for these magnitudes.
    xored = pi ^ oi                      # (BM, BD) int32

    # int32 -> float32 numeric cast
    result = xored.to(tl.float32)        # (BM, BD)

    out_ptrs = out_ptr + offs_m[:, None] * D + offs_d[None, :]
    omask = m_mask[:, None] & d_mask[None, :]
    tl.store(out_ptrs, result, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        N = x.shape[0]
        D = x.shape[2]
        out = torch.empty((N, 1, D, D), dtype=torch.float32, device=x.device)
        BM = 8
        BD = 64
        grid = (triton.cdiv(N, BM), triton.cdiv(D, BD))
        _prod_xor_kernel[grid](x, self.other, out, N, D, BM=BM, BD=BD)
        return out
