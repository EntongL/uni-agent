import torch
import triton
import triton.language as tl


@triton.jit
def _mean_amax_kernel(x_ptr, mean_ptr, amax_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    total = tl.sum(x, axis=0)
    amax = tl.max(x, axis=0)
    tl.store(mean_ptr + row, total / N)
    tl.store(amax_ptr + row, amax)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super(ModelNew, self).__init__()
        self.dimension = dimension

    def forward(self, x):
        x = x.contiguous()
        if self.dimension == 1:
            rows, cols = x.shape[0], x.shape[1]
        else:
            rows, cols = x.shape[1], x.shape[0]
        mean = torch.empty(rows, dtype=x.dtype, device=x.device)
        amax = torch.empty(rows, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(cols)
        _mean_amax_kernel[(rows,)](x, mean, amax, cols, BLOCK=BLOCK)
        return mean, amax
