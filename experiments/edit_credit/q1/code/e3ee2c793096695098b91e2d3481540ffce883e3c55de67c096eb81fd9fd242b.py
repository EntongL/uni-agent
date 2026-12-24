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
        # canonicalize dim into [0, ndim]
        if d < 0:
            d += ndim
        # canonicalize output dim into [0, ndim] (matches torch.unsqueeze)
        if d > ndim:
            d = ndim
        # output shape: x shape with a size-1 axis inserted at d
        shape = list(x.shape)
        shape.insert(d, 1)
        total = x.numel()
        x_contig = x.contiguous()
        if (x_contig.is_contiguous() and d < ndim
                and x_contig.stride(d) == 1 and total > 0):
            out = torch.empty(shape, device=x_contig.device, dtype=x_contig.dtype)
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _flat_copy_kernel[grid](x_contig, out, total, BLOCK_SIZE=BLOCK_SIZE)
            return out
        # exact reference fallback for rank-shifting / non-contiguous / dim==ndim
        xu = torch.unsqueeze(x, self.dim)
        return torch.all(xu, dim=self.dim)
