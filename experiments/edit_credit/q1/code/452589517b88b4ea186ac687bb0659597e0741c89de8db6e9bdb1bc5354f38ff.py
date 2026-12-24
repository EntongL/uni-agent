import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + pid * N + offs, mask=mask, other=float('inf'))
    m = tl.min(x, axis=0)
    tl.store(out_ptr + pid, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M = shape[0]
        N = x.numel() // M
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        grid = (M,)
        _min_mul_kernel[grid](x, out, M, N, BLOCK=triton.next_power_of_2(N))
        return out
