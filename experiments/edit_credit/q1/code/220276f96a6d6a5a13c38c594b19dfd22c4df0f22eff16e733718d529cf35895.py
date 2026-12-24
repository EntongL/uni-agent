import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(X, Y, Out, M, N, input_size, BLOCK: tl.constexpr):
    if input_size == 1:
        # sum along dim 1 -> output shape (M,)
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        xv = tl.load(X + row * N + cols, mask=mask, other=0.0)
        yv = tl.load(Y + row * N + cols, mask=mask, other=0.0)
        eq = (xv == yv).to(xv.dtype)
        s = tl.sum(eq, axis=0)
        tl.store(Out + row, s)
    else:
        # sum along dim 0 -> output shape (N,)
        col = tl.program_id(0)
        rows = tl.arange(0, BLOCK)
        mask = rows < M
        xv = tl.load(X + rows * N + col, mask=mask, other=0.0)
        yv = tl.load(Y + rows * N + col, mask=mask, other=0.0)
        eq = (xv == yv).to(xv.dtype)
        s = tl.sum(eq, axis=0)
        tl.store(Out + col, s)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0] if self.input_size == 1 else x.shape[1],),
                          device=x.device, dtype=x.dtype)
        if self.input_size == 1:
            grid = (x.shape[0],)
        else:
            grid = (x.shape[1],)
        block = max(x.shape[0], x.shape[1])
        _eq_sum_kernel[grid](x, y, out, x.shape[0], x.shape[1], self.input_size,
                             BLOCK=block)
        return out
