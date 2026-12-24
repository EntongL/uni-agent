import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(X, DIVISOR, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Fused elementwise: OUT[i] = sigmoid(X[i]) / DIVISOR[i % D].
    # A fixed grid of 256 programs loops over tiles via tl.num_programs(0),
    # so each program handles multiple disjoint tiles.  All indexing is done on
    # the flattened 1-D tensor with a per-element mask (N is not a multiple of
    # BLOCK_SIZE), so no tile can write past its own elements.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    D = tl.num_programs(1)  # divisor length (== 64), broadcast over axis 1
    offs_d = tl.arange(0, D)
    dv = tl.load(DIVISOR + offs_d)  # [D]

    offs = tl.arange(0, BLOCK_SIZE)
    for t in range(pid, tl.cdiv(N, BLOCK_SIZE), npg):
        base = t * BLOCK_SIZE
        idx = base + offs  # [B]
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        sig = tl.sigmoid(x)  # 1 / (1 + exp(-x)), float32
        # divisor index: idx % D == idx & (D-1) because D is a power of two
        di = (idx & (D - 1)) % D  # [B]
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
        D = div_flat.numel()
        BLOCK_SIZE = 1024
        # Fixed grid of 256 programs (loop tiles) x D for the broadcasted divisor.
        _sigmoid_div_kernel[(256, D)](x, div_flat, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
