import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_off = tl.arange(0, BLOCK)
    mask = col_off < cols
    x = tl.load(x_ptr + row * cols + col_off, mask=mask, other=0.0)
    y = tl.load(y_ptr + row * cols + col_off, mask=mask, other=0.0)
    eq = (x == y).to(out_ptr.dtype.element_ty)
    total = tl.sum(eq, axis=0)
    tl.store(out_ptr + row, total)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        rows = x.shape[0]
        cols = x.shape[1]
        out = torch.empty((rows,), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(cols)
        _eq_sum_kernel[(rows,)](x, y, out, rows, cols, BLOCK=BLOCK)
        return out
