import torch
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, Out, R, C: tl.constexpr, RBLOCK: tl.constexpr, CBLOCK: tl.constexpr):
    # One program per output row (n = program id). Reduce over the full channel axis
    # in small CBLOCK-tile steps so each on-chip tile stays small; then log2.
    n = tl.program_id(0)
    for r0 in range(0, R, RBLOCK):
        rb = r0 + tl.arange(0, RBLOCK)
        acc = tl.full((RBLOCK,), float('-inf'), dtype=X.dtype.element_ty)
        for c0 in range(0, C, CBLOCK):
            cb = c0 + tl.arange(0, CBLOCK)
            v = tl.load(X + (n * C + cb)[:, None] * R + rb[None, :])
            acc = tl.maximum(acc, tl.max(v, axis=0))
        tl.store(Out + n * R + rb, tl.log2(acc))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, S = x.shape
        R = H * S
        out = torch.empty((N, H, S), dtype=x.dtype, device=x.device)
        RBLOCK = 32
        CBLOCK = 32
        grid = (N,)
        _probe_kernel[grid](x, out, R, C, RBLOCK=RBLOCK, CBLOCK=CBLOCK)
        return out
