import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.cdiv(n_elements, BLOCK_SIZE)
    # carry from previous blocks
    running = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for b in range(pid):
        idx = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        vals = tl.load(x_ptr + idx, mask=mask, other=0)
        running += tl.sum(vals, axis=0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < n_elements
    vals = tl.load(x_ptr + idx, mask=mask, other=0)
    cum = running + tl.cumsum(vals, axis=0)
    tl.store(out_ptr + idx, cum - 1, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        numel = x.numel()
        flat_x = x.reshape(-1)
        flat_out = out.reshape(-1)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _cumsum_sub_kernel[grid](flat_x, flat_out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
