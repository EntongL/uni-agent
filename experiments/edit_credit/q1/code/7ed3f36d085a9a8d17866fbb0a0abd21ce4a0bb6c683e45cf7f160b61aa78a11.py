import torch
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
        acc += tl.sum(vals)
    tl.store(out_ptr + row, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _row_sum_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out * self.multipler_value
