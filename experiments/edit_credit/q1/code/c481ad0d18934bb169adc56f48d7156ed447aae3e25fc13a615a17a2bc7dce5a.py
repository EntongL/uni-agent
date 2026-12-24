import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * N
    y_base = y_ptr + row * N
    total = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        xv = tl.load(x_base + cols, mask=mask, other=0.0)
        yv = tl.load(y_base + cols, mask=mask, other=0.0)
        total += tl.sum((xv == yv).to(tl.int32))
    tl.store(out_ptr + row, total)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape[:-1], device=x.device, dtype=torch.int32)
        N = x.shape[-1]
        grid = (x.shape[0],)
        _eq_sum_kernel[grid](x, y, out, x.shape[0], N, BLOCK_N=128)
        return out
