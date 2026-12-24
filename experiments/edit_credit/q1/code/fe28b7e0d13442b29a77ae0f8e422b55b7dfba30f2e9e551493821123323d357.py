import torch
import triton
import triton.language as tl


@triton.jit
def _mean_norm_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / N
    diff = x - mean
    norm = tl.sqrt(tl.sum(diff * diff))
    tl.store(out_ptr + row * N + offs, tl.full([BLOCK], norm, dtype=x.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, data_shape):
        super(ModelNew, self).__init__()
        self.data_shape = data_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK = triton.next_power_of_2(N)
        _mean_norm_kernel[(x.shape[0],)](x, out, N, BLOCK=BLOCK)
        return out
