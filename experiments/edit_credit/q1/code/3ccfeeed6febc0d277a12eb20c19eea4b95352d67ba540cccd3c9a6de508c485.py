import torch
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(x_ptr, out_ptr, N, K, BLOCK: tl.constexpr):
    # out shape: (N, K, BLOCK) ; out[n, k, i] = floor(x[n, i])
    n = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + n * N + offs, mask=mask)
    vals = tl.floor(vals)
    # stack along dim 1: for each k in [0, K), out[n, k, i] = vals[i]
    for k in range(K):
        tl.store(out_ptr + (n * K + k) * N + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        K = self.dim_size
        out = torch.empty((x.shape[0], K, N), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (x.shape[0], triton.cdiv(N, BLOCK))
        _floor_stack_kernel[grid](x, out, N, K, BLOCK=BLOCK)
        return out
