import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=tl.full([BLOCK_N], 0.0, dtype=tl.float32))
    m = tl.min(x, axis=0)
    tl.store(Out + row, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty(shape[0], dtype=x.dtype, device=x.device)
        grid = (shape[0],)
        _min_mul_kernel[grid](x, out, shape[0], shape[-1], BLOCK_N=shape[-1])
        return out
