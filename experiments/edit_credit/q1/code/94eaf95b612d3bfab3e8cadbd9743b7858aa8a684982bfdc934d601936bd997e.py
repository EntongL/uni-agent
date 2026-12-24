import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     N, D,
                     BM: tl.constexpr, BD: tl.constexpr):
    # Reference math, kept element-wise in Triton:
    #   p  = prod over x dim 1 (size 3)      -> (N,1,D,D)
    #   x  = bitwise_xor(p.to(int), o.to(int)).to(float)
    #
    # Output shape mirrors the reference exactly: (N, 1, D, D).
    #   out[m,0,d1,d2] = prod_k x[m,k,d1,d2]  ^  o[0,d2]
    #   (x linear idx = m*(3*D*D) + k*(D*D) + d1*D + d2 ; o idx = d2)
    #   (out linear idx = m*(D*D) + d1*D + d2)
    pid_m = tl.program_id(0)
    pid_d1 = tl.program_id(1)
    pid_d2 = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d1 = pid_d1 * BD + tl.arange(0, BD)
    offs_d2 = pid_d2 * BD + tl.arange(0, BD)

    m_mask = offs_m < N
    d1_mask = offs_d1 < D
    d2_mask = offs_d2 < D
    kmask = m_mask[:, None] & d1_mask[None, :]

    # base[m,d1] = m*(3*D*D) + d1*D ; the d2 tile offset is added per load.
    base = offs_m[:, None] * (3 * D * D) + offs_d1[None, :] * D

    # other[d2] (1,D,D): linear idx = d2 (broadcast over m and d1).
    o = tl.load(other_ptr + offs_d2, mask=d2_mask, other=0.0)  # (BD,)
    oi = o.to(tl.int32)

    for d2 in tl.range(pid_d2 * BD, D, BD):
        d2_offs = d2 + tl.arange(0, BD)
        # load x[m, k, d1, d2] for k = 0,1,2
        x0 = tl.load(x_ptr + base + 0 * (D * D) + d2_offs[None, :],
                     mask=kmask, other=1.0)
        x1 = tl.load(x_ptr + base + 1 * (D * D) + d2_offs[None, :],
                     mask=kmask, other=1.0)
        x2 = tl.load(x_ptr + base + 2 * (D * D) + d2_offs[None, :],
                     mask=kmask, other=1.0)

        # product over the size-3 axis (float32, matches torch.prod)
        p = (x0 * x1) * x2  # (BM, BD)

        # numeric float->int (round-to-zero, matches torch .type(int) for small mags)
        pi = p.to(tl.int32)
        xored = pi ^ oi  # (BM, BD)
        result = xored.to(tl.float32)  # (BM, BD)

        out_offs = (offs_m[:, None] * (D * D)
                    + offs_d1[None, :] * D
                    + d2_offs[None, :])
        tl.store(out_ptr + out_offs, result, mask=kmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        N, K, D, D2 = x.shape
        out = torch.empty((N, 1, D, D2), dtype=torch.float32, device=x.device)
        BM = 8
        BD = 64
        grid = (triton.cdiv(N, BM), triton.cdiv(D, BD), triton.cdiv(D2, BD))
        _prod_xor_kernel[grid](x, self.other, out, N, D, BM=BM, BD=BD)
        return out
