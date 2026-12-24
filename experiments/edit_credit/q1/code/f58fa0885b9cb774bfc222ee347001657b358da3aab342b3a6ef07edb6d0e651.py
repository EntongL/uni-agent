import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    val = tl.load(base + offs, mask=mask, other=0.0)
    val = tl.cumsum(val, axis=0) - 1
    tl.store(out_ptr + row * n + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = self.dim
        if dim < 0:
            dim = x.dim() + dim
        if x.dim() == 1:
            x2 = x
            rows = 1
        else:
            x2 = x.movedim(dim, -1).contiguous()
            rows = x2.numel() // x2.shape[-1]
        n = x2.shape[-1]
        out = torch.empty_like(x2, dtype=self.dtype)
        BLOCK_SIZE = triton.next_power_of_2(n)
        _cumsum_sub1_kernel[(rows,)](x2, out, n, BLOCK_SIZE=BLOCK_SIZE)
        if x.dim() == 1:
            return out
        return out.movedim(-1, dim)
