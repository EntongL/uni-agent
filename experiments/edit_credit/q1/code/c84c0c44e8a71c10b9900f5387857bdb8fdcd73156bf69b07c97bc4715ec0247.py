import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def argmin_kernel(x_ptr, out_ptr, total, N,
                  outer, inner, stride_out, stride_red,
                  BLOCK: tl.constexpr):
    # Each program handles one (or more) output positions. The reduction
    # dimension (size N) is addressed via stride_red; output positions are
    # laid out with stride_out between consecutive positions.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for o in range(pid, total, nprog):
        base = x_ptr + o.to(tl.int64) * stride_out
        best_val = float("inf")
        best_idx = 0
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            ptrs = base + offs.to(tl.int64) * stride_red
            vals = tl.load(ptrs, mask=mask, other=float("inf")).to(tl.float32)
            # argmin returns the FIRST (smallest) index among equal minima.
            # Only a strictly smaller value may replace the current best.
            better = (vals < best_val) & mask
            idx = offs.to(tl.int32)
            cval = tl.min(tl.where(better, vals, float("inf")))
            cidx = tl.min(tl.where(better, idx, 2147483647))
            if cval < best_val:
                best_val = cval
                best_idx = cidx
        tl.store(out_ptr + o, best_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        dim = self.dim
        if dim < 0:
            dim = x.dim() + dim
        ndim = x.dim()
        shape = list(x.shape)
        N = shape[dim]

        outer = 1
        for i in range(dim):
            outer *= shape[i]
        inner = 1
        for i in range(dim + 1, ndim):
            inner *= shape[i]

        total = outer * inner
        out_shape = shape[:dim] + shape[dim + 1:]
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)

        # stride (in elements) between consecutive output positions
        stride_out = inner
        # stride (in elements) between consecutive reduction elements
        stride_red = 1

        grid = (256,)
        argmin_kernel[grid](x, out, total, N,
                            outer, inner, stride_out, stride_red,
                            BLOCK=1024)
        return out
