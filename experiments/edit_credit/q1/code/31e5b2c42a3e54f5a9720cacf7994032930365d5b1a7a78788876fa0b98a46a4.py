import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + row * N + offs, mask=mask, other=0.0)
    eq = (x == y).to(tl.float32)
    total = tl.sum(eq, axis=0)
    tl.store(out_ptr + row, total)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        N = x.shape[1]
        BLOCK = triton.next_power_of_2(N)
        _eq_sum_kernel[(x.shape[0],)](x, y, out, N, BLOCK=BLOCK)
        return out
