import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, OTHER, OUT,
                     B, P, H, W,
                     TOTAL,
                     NUM_PROGS,
                     BLOCK_SIZE: tl.constexpr):
    # x layout: (B, P, H, W) contiguous. prod over dim=1 (P values) -> (B, 1, H, W).
    # other layout: (1, H, W) contiguous -> flat index h*W + w.
    # out layout: (B, 1, H, W) contiguous -> flat index (b*H + h)*W + w.
    # Flat output index p = (b*H + h)*W + w.

    start = tl.program_id(0) * BLOCK_SIZE
    stride = NUM_PROGS * BLOCK_SIZE

    for base in tl.range(start, TOTAL, stride):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < TOTAL

        # decompose flat output index into (b, h, w)
        w = offs % W
        tmp = offs // W
        h = tmp % H
        b = tmp // H

        # x[b, pp, h, w] flat = ((b*P + pp)*H + h)*W + w
        base_off = ((b * P) * H + h) * W + w
        stride_p = H * W

        x0 = tl.load(X + base_off + 0 * stride_p, mask=mask, other=0.0)
        x1 = tl.load(X + base_off + 1 * stride_p, mask=mask, other=0.0)
        x2 = tl.load(X + base_off + 2 * stride_p, mask=mask, other=0.0)
        prod = x0 * x1 * x2

        a = prod.to(tl.int64)

        o = tl.load(OTHER + h * W + w, mask=mask, other=0.0)
        o64 = o.to(tl.int64)

        r = a ^ o64
        out = r.to(tl.float32)

        tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, P, H, W = x.shape
        TOTAL = B * H * W
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 256
        NUM_PROGS = 256
        grid = (NUM_PROGS,)
        _prod_xor_kernel[grid](
            x, self.other, out,
            B, P, H, W,
            TOTAL,
            NUM_PROGS,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
