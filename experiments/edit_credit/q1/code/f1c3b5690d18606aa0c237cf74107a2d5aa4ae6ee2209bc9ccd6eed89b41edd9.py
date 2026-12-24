import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_flat_kernel(X, Out, R, total, BLOCK: tl.constexpr):
    # Reference: torch.repeat_interleave(x, R) with x flattened to 1-D.
    # out[k*R + j] = x[k] for j in [0, R).  One program copies one tile of
    # contiguous output positions; source index is offs // R (elementwise).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    src = offs // R
    x = tl.load(X + src, mask=mask, other=0.0)
    tl.store(Out + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        x = torch.clone(x)
        n = x.numel()
        out = torch.empty(n * R, device=x.device, dtype=x.dtype)
        total = n * R
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _repeat_interleave_flat_kernel[grid](x, out, R, total, BLOCK=BLOCK)
        return out
