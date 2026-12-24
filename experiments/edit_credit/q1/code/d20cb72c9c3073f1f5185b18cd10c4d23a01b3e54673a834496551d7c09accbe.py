import torch
import triton
import triton.language as tl


@triton.jit
def _flat_copy_kernel(src, dst, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    v = tl.load(src + offs, mask=mask)
    tl.store(dst + offs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.dim
        ndim = x.ndim
        if ndim == 0:
            return x
        if d < 0:
            d += ndim
        if d > ndim:
            d = ndim
        shape = list(x.shape)
        shape.insert(d, 1)
        total = x.numel()
        if (x.is_contiguous() and d < ndim
                and x.stride(d) == 1 and total > 0):
            out = torch.empty(shape, device=x.device, dtype=x.dtype)
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _flat_copy_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
            return out
        xu = torch.unsqueeze(x, self.dim)
        return torch.all(xu, dim=self.dim)
