import torch
import triton
import triton.language as tl


@triton.jit
def _mean_amax_kernel(x_ptr, mean_ptr, amax_ptr, M, N, dim, BLOCK: tl.constexpr):
    if dim == 1:
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
        m = tl.sum(vals, axis=0) / N
        a = tl.max(vals, axis=0)
        tl.store(mean_ptr + row, m)
        tl.store(amax_ptr + row, a)
    else:
        col = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < M
        vals = tl.load(x_ptr + offs * N + col, mask=mask, other=0.0)
        m = tl.sum(vals, axis=0) / M
        a = tl.max(vals, axis=0)
        tl.store(mean_ptr + col, m)
        tl.store(amax_ptr + col, a)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super(ModelNew, self).__init__()
        self.dimension = dimension

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        dim = self.dimension
        if dim == 1:
            out_shape = (M,)
            grid = (M,)
        else:
            out_shape = (N,)
            grid = (N,)
        mean = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        amax = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        BLOCK = max(M, N)
        _mean_amax_kernel[grid](x, mean, amax, M, N, dim, BLOCK=BLOCK)
        return mean, amax
