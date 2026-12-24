import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, M, N, input_size, BLOCK: tl.constexpr):
    # Single program computes the full reduction.
    if input_size == 1:
        # out[M]: sum over columns
        for m in range(0, M):
            acc = tl.zeros((BLOCK,), dtype=tl.int32)
            for start in range(0, N, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                mask = cols < N
                xv = tl.load(x_ptr + m * N + cols, mask=mask, other=0.0)
                yv = tl.load(y_ptr + m * N + cols, mask=mask, other=0.0)
                acc += (xv == yv).to(tl.int32)
            tl.store(out_ptr + m, tl.sum(acc, axis=0).to(tl.int64))
    else:
        # out[N]: sum over rows
        for n in range(0, N):
            acc = tl.zeros((BLOCK,), dtype=tl.int32)
            for start in range(0, M, BLOCK):
                rows = start + tl.arange(0, BLOCK)
                mask = rows < M
                xv = tl.load(x_ptr + rows * N + n, mask=mask, other=0.0)
                yv = tl.load(y_ptr + rows * N + n, mask=mask, other=0.0)
                acc += (xv == yv).to(tl.int32)
            tl.store(out_ptr + n, tl.sum(acc, axis=0).to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        if self.input_size == 1:
            out = torch.empty(M, dtype=torch.int64, device=x.device)
        else:
            out = torch.empty(N, dtype=torch.int64, device=x.device)
        _eq_sum_kernel[(1,)](x, y, out, M, N, self.input_size, BLOCK=128)
        return out
