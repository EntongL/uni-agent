import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(X, DIVISOR, OUT, N, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # Fused elementwise: OUT[i] = sigmoid(X[i]) / DIVISOR[i % D].
    # X is read as a flat 1-D contiguous tensor (shape (B,H,W,1) == flat, and we
    # .contiguous() before launch), so linear index i is exact.  A fixed grid of
    # 256 programs loops over tiles via tl.num_programs(0); every tile carries a
    # per-element mask (N is not a multiple of BLOCK_SIZE), so no tile writes past
    # its own elements and no gather/scatter can cross a tile boundary.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    offs_d = tl.arange(0, D)  # D is constexpr (64)
    dv = tl.load(DIVISOR + offs_d)  # [D]

    offs = tl.arange(0, BLOCK_SIZE)
    for t in range(pid, tl.cdiv(N, BLOCK_SIZE), npg):
        base = t * BLOCK_SIZE
        idx = base + offs  # [B]
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        sig = tl.sigmoid(x)  # 1 / (1 + exp(-x)), float32
        # divisor index: i % D == i & (D-1) because D is a power of two
        di = idx & (D - 1)  # [B]
        d = tl.gather(dv, di, 0)  # [B]
        r = sig / d
        tl.store(OUT + idx, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        div_flat = self.divisor.reshape(-1).contiguous()
        D = div_flat.numel()  # 64
        BLOCK_SIZE = 1024
        # Fixed grid of 256 programs looping tiles via tl.num_programs(0).
        _sigmoid_div_kernel[(256,)](x, div_flat, out, N, D=D, BLOCK_SIZE=BLOCK_SIZE)
        return out
