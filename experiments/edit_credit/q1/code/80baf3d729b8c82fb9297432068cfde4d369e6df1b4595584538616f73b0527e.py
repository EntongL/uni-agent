import torch
import triton
import triton.language as tl


@triton.jit
def _eq_log10_kernel(X, Y, OUT, eps, total_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < total_elements
    block_ptr = block_offset + tl.arange(0, BLOCK_SIZE)
    x_val = tl.load(X + block_ptr, mask=block_mask)
    y_val = tl.load(Y + block_ptr, mask=block_mask)
    eq_mask = (x_val == y_val).to(tl.float32)
    arg = eq_mask + eps
    LOG10E = 0.4342944819032518  # log10(e) = 1 / ln(10)
    result = tl.log(arg) * LOG10E
    tl.store(OUT + block_ptr, result, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x, dtype=torch.float32)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        num_blocks = triton.cdiv(total_elements, BLOCK_SIZE)
        _eq_log10_kernel[(num_blocks,)](x, y, out, self.eps, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
