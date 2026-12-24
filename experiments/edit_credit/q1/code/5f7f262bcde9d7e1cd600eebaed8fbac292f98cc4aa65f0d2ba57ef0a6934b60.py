import torch
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, Out, N, R, C: tl.constexpr, RBLOCK: tl.constexpr):
    # One program per output row. 256-program fixed grid, loop rows with num_programs(0).
    n0 = tl.program_id(0)
    NPG = tl.num_programs(0)
    # Each program handles every NPG-th row: n = n0, n0+NPG, ...
    for n in range(n0, N, NPG):
        for r0 in range(0, R, RBLOCK):
            rb = r0 + tl.arange(0, RBLOCK)
            # Reduce over the full channel axis in small C-loop steps (small tile each).
            acc = tl.full((RBLOCK,), float('-inf'), dtype=X.dtype.element_ty)
            for ci in range(0, C):
                v = tl.load(X + (n * C + ci) * R + rb)
                acc = tl.maximum(acc, v)
            tl.store(Out + n * R + rb, tl.log2(acc))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, S = x.shape
        R = H * S
        out = torch.empty((N, H, S), dtype=x.dtype, device=x.device)
        RBLOCK = 128
        grid = (256,)
        _probe_kernel[grid](x, out, N, R, C, RBLOCK=RBLOCK)
        return out
