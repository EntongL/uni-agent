import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     B, R, M, N,
                     NPROG: tl.constexpr,
                     BN: tl.constexpr):
    pid = tl.program_id(0)
    for p in tl.range(0, NPROG):
        g = pid + p * NPROG
        if g >= B:
            continue
        b = g
        for r in tl.range(0, R):
            acc = tl.full((BN,), 1.0, dtype=tl.float32)
            for m0 in tl.range(0, M, BN):
                row0 = (b * R + r) * M + m0
                i = tl.arange(0, BN)
                vals = tl.load(x_ptr + (row0 * N + i) * N + i)
                acc = acc * vals
            i = tl.arange(0, BN)
            m0 = i // BN
            n0 = i % BN
            o = tl.load(other_ptr + r * M + m0 * N + n0)
            y = (acc.to(tl.int64) ^ o).to(tl.float32)
            tl.store(out_ptr + b * M * N + i, y)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, R, M, N = x.shape
        other = self.other
        if other.dim() == 3:
            other = other[0]
        x3d = x.contiguous().view(B * R, M, N)
        o2d = other.contiguous().view(R, M, N)
        out = torch.empty((B, 1, M, N), dtype=torch.float32, device=x.device)
        out2d = out.view(B, M * N)

        NPROG = 256
        BN = 8
        _prod_xor_kernel[(NPROG,)](
            x3d, o2d, out2d,
            B, R, M, N,
            NPROG=NPROG, BN=BN,
        )
        return out
