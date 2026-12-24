import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, K, BLOCK: tl.constexpr):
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
        k = x.shape[-1]
        n = x.numel() // k
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        grid = (n,)
        _min_mul_kernel[grid](x, out, k, BLOCK=triton.next_power_of_2(k))
        return out
