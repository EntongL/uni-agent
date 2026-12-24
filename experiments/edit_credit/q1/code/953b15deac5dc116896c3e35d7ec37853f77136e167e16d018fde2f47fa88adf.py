import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_reduce_kernel(in_ptr, out_ptr,
                       R, S, K,  # R = outer (non-reduced) size, S = inner (non-reduced) size, K = reduction length
                       BLOCK: tl.constexpr):
    # Input is contiguous and reshaped to [R, S, K] where K is the reduction
    # axis. Each output element is the min over a contiguous run of K elements.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for o in range(pid, R * S, nprog):
        r = o // S
        s = o % S
        rowbase = in_ptr + (r * S + s) * K
        best = tl.full((), float("inf"), dtype=tl.float32)
        for start in range(0, K, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < K
            vals = tl.load(rowbase + offs, mask=mask, other=float("inf"))
            best = tl.minimum(best, tl.min(vals, axis=0))
        tl.store(out_ptr + o, best)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = self.dim
        if dim < 0:
            dim = x.dim() + dim
        src = x.contiguous()
        shape = list(src.shape)
        R = 1
        for i in range(dim):
            R *= shape[i]
        S = 1
        for i in range(dim + 1, len(shape)):
            S *= shape[i]
        K = shape[dim]
        src = src.view(R, S, K)
        out = torch.empty(R, S, device=src.device, dtype=src.dtype)
        grid = (256,)
        BLOCK = 1024
        _min_reduce_kernel[grid](src, out, R, S, K, BLOCK=BLOCK, num_warps=4)
        out_shape = shape[:dim] + shape[dim + 1:]
        return out.view(out_shape)
