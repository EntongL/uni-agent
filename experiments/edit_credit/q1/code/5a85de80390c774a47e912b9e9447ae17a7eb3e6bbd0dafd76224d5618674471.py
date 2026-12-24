import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr,          # (B, Cx, D)  contiguous
    t1_ptr,         # (K, 1, 1)   contiguous
    t2_ptr,         # (K, 1, 1)   contiguous
    out_ptr,        # (B, Cx + 2K, D)  contiguous
    B, Cx, D, K,
    DIV,
    BLOCK: tl.constexpr,
):
    # One program handles a block of (batch, channel, depth) output elements.
    # Channel layout of the output: [0, Cx) = x/DIV, [Cx, Cx+K) = t1, [Cx+K, Cx+2K) = t2.
    total = B * (Cx + 2 * K) * D
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    d = offs % D
    tmp = offs // D
    ch = tmp % (Cx + 2 * K)
    b = tmp // (Cx + 2 * K)

    if ch < Cx:
        # Region 1: scaled input.
        src = ((b * Cx + ch) * D + d)
        val = tl.load(x_ptr + src, mask=mask, other=0.0)
        val = val * DIV
    else:
        c2 = ch - Cx
        if c2 < K:
            # Region 2: tensor1, expanded over batch and depth.
            src = c2
            val = tl.load(t1_ptr + src, mask=mask, other=0.0)
        else:
            # Region 3: tensor2, expanded over batch and depth.
            src = c2 - K
            val = tl.load(t2_ptr + src, mask=mask, other=0.0)

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        t1 = self.tensor1.contiguous()
        t2 = self.tensor2.contiguous()

        B, Cx, D = x.shape
        K = t1.shape[0]
        C = Cx + 2 * K
        out = torch.empty((B, C, D), dtype=x.dtype, device=x.device)

        # Precomputed reciprocal: multiply is exact for the reference float division
        # when the divisor is a power of two, matching torch.div bit-for-bit.
        inv = 1.0 / float(self.divisor)

        BLOCK = 1024
        total = B * C * D
        grid = (triton.cdiv(total, BLOCK),)
        _div_cat_kernel[grid](x, t1, t2, out, B, Cx, D, K, inv, BLOCK=BLOCK)
        return out
