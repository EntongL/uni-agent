import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(X, Y, Out, ROWS, COLS, ROW_STRIDE, COL_STRIDE, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, ROWS, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        mask = idx < ROWS
        xv = tl.load(X + (idx + r * ROW_STRIDE) * COLS + c, mask=mask, other=0.0)
        yv = tl.load(Y + (idx + r * ROW_STRIDE) * COLS + c, mask=mask, other=0.0)
        acc += tl.where(xv == yv, 1.0, 0.0)
    tl.store(Out + r * COLS + c, tl.sum(acc, axis=0).to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        rows, cols = x.shape
        if self.input_size == 0:
            out = torch.empty((cols,), dtype=torch.float32, device=x.device)
            grid = (1, cols)
            row_stride = 1
        else:
            out = torch.empty((rows,), dtype=torch.float32, device=x.device)
            grid = (rows, 1)
            row_stride = cols
        _eq_sum_kernel[grid](x, y, out, rows, cols, row_stride, cols, BLOCK=128)
        return out
