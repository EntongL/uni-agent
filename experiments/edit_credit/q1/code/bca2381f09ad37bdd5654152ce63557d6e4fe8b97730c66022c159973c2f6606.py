import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    col = tl.program_id(0)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    for start in range(0, M, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < M
        xv = tl.load(x_ptr + offs * N + col, mask=mask, other=0.0)
        yv = tl.load(y_ptr + offs * N + col, mask=mask, other=0.0)
        acc += tl.where(xv == yv, 1, 0).to(tl.int64)
    tl.store(out_ptr + col, tl.sum(acc, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError("expected 2D tensors")
        M, N = x.shape
        out = torch.empty((N,), device=x.device, dtype=torch.int64)
        _eq_sum_kernel[(N,)](x, y, out, M, N, BLOCK_SIZE=64)
        return out
