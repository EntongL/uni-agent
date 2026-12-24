import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_one_hot_kernel(x_ptr, out_ptr, num_classes, height, width,
                        BLOCK: tl.constexpr, NC: tl.constexpr):
    batch = tl.program_id(0)
    # x layout: [batch, num_classes, height, width]
    base = batch * num_classes * height * width
    total = height * width
    for idx in range(0, total, BLOCK):
        offs = idx + tl.arange(0, BLOCK)
        mask = offs < total
        # load [BLOCK, NC] tile: x[batch, c, pos]
        c = tl.arange(0, NC)
        # offset = base + c*height*width + pos  -> shape [BLOCK, NC]
        tile = tl.load(x_ptr + base + c[None, :] * height * width + offs[:, None],
                       mask=mask[:, None], other=float('-inf'))
        tile = tl.math.erf(tile)
        best_val = tl.max(tile, axis=1)
        # argmax: first index where tile == best_val
        eq = (tile == best_val[:, None])
        # pick smallest c: multiply by (1 - c) weighting won't work; use cumsum trick
        # argmax = sum over c of (c * eq * (no earlier eq))
        # simpler: best_idx = sum(c * eq) - sum of earlier... use:
        # since we want first occurrence, compute mask of first True along axis
        # first = eq & ~(cumsum(eq, axis=1) > 1)
        cum = tl.cumsum(eq.to(tl.int32), axis=1)
        first = eq & (cum == 1)
        best_idx = tl.sum(first.to(tl.int32) * c[None, :], axis=1)
        # out layout: [batch, height, width, num_classes]
        out_base = batch * total
        for cc in tl.static_range(0, NC):
            is_match = (best_idx == cc) & mask
            tl.store(out_ptr + out_base + offs * num_classes + cc,
                     tl.where(is_match, 1, 0), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch, num_classes, height, width = x.shape
        out = torch.empty((batch, height, width, num_classes),
                          dtype=torch.int64, device=x.device)
        BLOCK = 256
        grid = (batch,)
        _erf_one_hot_kernel[grid](
            x, out, num_classes, height, width,
            BLOCK=BLOCK, NC=num_classes,
        )
        return out
