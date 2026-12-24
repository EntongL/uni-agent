import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def max_reduce_kernel(x_ptr, out_ptr,
                       N, K,  # N = rows (output elements), K = reduction length
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for row in range(pid, N, nprog):
        base = row * K
        best = tl.full((), float("-inf"), dtype=tl.float32)
        for start in range(0, K, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < K
            vals = tl.load(x_ptr + base + offs, mask=mask, other=float("-inf"))
            best = tl.maximum(best, tl.max(vals, axis=0))
        tl.store(out_ptr + row, best)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = self.dim
        if dim < 0:
            dim = x.dim() + dim
        src = x.contiguous()
        N = src.shape[dim]
        K = src.numel() // N
        # Move the reduced dim to the last axis so each output element is a
        # contiguous span of length K.
        perm = [d for d in range(x.dim()) if d != dim] + [dim]
        src = src.permute(perm).contiguous()
        out = torch.empty(N, K, device=src.device, dtype=src.dtype)
        grid = (256,)
        BLOCK = 1024
        max_reduce_kernel[grid](src, out, N, K, BLOCK=BLOCK)
        # `out` is (N, K) with N being the reduced dim (now last in perm).
        # Move it back to its original position (dim).
        return out.movedim(0, dim).contiguous()
