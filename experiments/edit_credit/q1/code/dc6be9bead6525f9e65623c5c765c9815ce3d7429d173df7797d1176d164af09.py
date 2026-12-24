import torch
import triton
import triton.language as tl


@triton.jit
def _eq_log10_kernel(x_ptr, y_ptr, out_ptr, n_elements, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    eq = (x == y).to(tl.float32)
    val = tl.log(eq + eps) / 2.302585092994046
    tl.store(out_ptr + offsets, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_log10_kernel[grid](x, y, out, n_elements, self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return out
