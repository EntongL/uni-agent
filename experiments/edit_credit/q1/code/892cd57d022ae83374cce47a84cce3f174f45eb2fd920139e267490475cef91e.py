import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, K, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < K
    x = tl.load(X + pid * K + offs, mask=mask, other=float('inf'))
    m = tl.min(x)
    tl.store(Out + pid, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty((shape[0],), dtype=x.dtype, device=x.device)
        k = x.numel() // shape[0]
        grid = (shape[0],)
        _min_mul_kernel[grid](x, out, k, shape[0], BLOCK=triton.next_power_of_2(k))
        return out
