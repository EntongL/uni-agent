import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_reduce_kernel(in_ptr, out_ptr, dim_size, num_outputs, BLOCK: tl.constexpr):
    # Fixed grid; each program loops over a tile of output elements. The
    # reduction dimension is the innermost (contiguous) axis, so the input is
    # laid out in memory as [num_outputs, dim_size].
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for o in range(pid, num_outputs, nprog):
        base = in_ptr + o * dim_size
        acc = tl.full((BLOCK,), float("inf"), dtype=tl.float32)
        for off in range(0, dim_size, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < dim_size
            vals = tl.load(base + idx, mask=mask, other=float("inf"))
            acc = tl.minimum(acc, vals)
        out_val = tl.min(acc, axis=0)
        tl.store(out_ptr + o, out_val)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        dim = self.dim
        if dim < 0:
            dim = x.dim() + dim
        shape = list(x.shape)
        dim_size = shape[dim]
        out_shape = shape[:dim] + shape[dim + 1:]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        out_flat = out.reshape(-1)
        in_flat = x.reshape(-1)
        num_outputs = out_flat.numel()
        BLOCK = 1024
        grid = (256,)
        _min_reduce_kernel[grid](
            in_flat, out_flat, dim_size, num_outputs, BLOCK=BLOCK, num_warps=4
        )
        return out
