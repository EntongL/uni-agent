import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, OTHER, OUT,
                     B, M, N, D,
                     TOTAL,
                     NUM_PROGS,
                     BLOCK_SIZE: tl.constexpr):
    # Each program processes a strided set of flat output positions.
    # Flat output index p encodes (b, i, j) with p = (b*M + i)*N + j.
    # out layout (B, 1, M, N) -> same flat index.

    start = tl.program_id(0) * BLOCK_SIZE
    stride = NUM_PROGS * BLOCK_SIZE

    for base in tl.range(start, TOTAL, stride):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < TOTAL

        # decompose flat output index into (b, i, j)
        j = offs % N
        tmp = offs // N
        i = tmp % M
        b = tmp // M

        # x layout (B, M, N, D): element x[b, m, i, j] at flat
        #   ((b*M + i)*N + j)*D + m*(N*D)
        # product over m in [0,3) of x[b, m, i, j]
        base_off = ((b * M + i) * N + j) * D
        stride_m = N * D

        m0 = tl.load(X + base_off + 0 * stride_m, mask=mask, other=0.0)
        m1 = tl.load(X + base_off + 1 * stride_m, mask=mask, other=0.0)
        m2 = tl.load(X + base_off + 2 * stride_m, mask=mask, other=0.0)
        prod = m0 * m1 * m2

        a = prod.to(tl.int64)

        o = tl.load(OTHER + i * N + j, mask=mask, other=0.0)
        o64 = o.to(tl.int64)

        r = a ^ o64
        out = r.to(tl.float32)

        tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, M, N, D = x.shape
        TOTAL = B * M * N
        out = torch.empty((B, 1, M, N), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 256
        NUM_PROGS = 256
        grid = (NUM_PROGS,)
        _prod_xor_kernel[grid](
            x, self.other, out,
            B, M, N, D,
            TOTAL,
            NUM_PROGS,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
