import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, cols, sum_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if sum_dim == 0:
        # sum along dim 0 -> output has shape (cols,)
        # each program handles one output column
        col = tl.program_id(1)
        acc = tl.zeros((BLOCK,), dtype=tl.int32)
        for r0 in range(0, cols, BLOCK):
            rows = r0 + tl.arange(0, BLOCK)
            mask = rows < cols
            xv = tl.load(x_ptr + rows * cols + col, mask=mask, other=0)
            yv = tl.load(y_ptr + rows * cols + col, mask=mask, other=0)
            acc += (xv == yv).to(tl.int32)
        tl.store(out_ptr + col, tl.sum(acc))
    else:
        # sum along dim 1 -> output has shape (rows,)
        acc = tl.zeros((BLOCK,), dtype=tl.int32)
        for c0 in range(0, cols, BLOCK):
            cs = c0 + tl.arange(0, BLOCK)
            mask = cs < cols
            xv = tl.load(x_ptr + row * cols + cs, mask=mask, other=0)
            yv = tl.load(y_ptr + row * cols + cs, mask=mask, other=0)
            acc += (xv == yv).to(tl.int32)
        tl.store(out_ptr + row, tl.sum(acc))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        rows, cols = x.shape
        if self.input_size == 0:
            out = torch.empty((cols,), dtype=torch.int64, device=x.device)
            grid = (1, cols)
        else:
            out = torch.empty((rows,), dtype=torch.int64, device=x.device)
            grid = (rows, 1)
        BLOCK = 64
        _eq_sum_kernel[grid](x, y, out, cols, self.input_size, BLOCK=BLOCK)
        return out
