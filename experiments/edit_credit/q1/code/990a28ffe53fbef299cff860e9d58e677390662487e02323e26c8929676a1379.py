import torch
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # out shape: (1, N, N) ; out[0, k, i] = floor(x[i])
    k = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask)
    vals = tl.floor(vals)
    tl.store(out_ptr + k * N + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((1, N, N), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (N, triton.cdiv(N, BLOCK))
        _floor_stack_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
