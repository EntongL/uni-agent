import torch
import triton
import triton.language as tl


@triton.jit
def _min_scalar_kernel(X, Out, N, reduction_ratio, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask, other=float('inf'))
    mn = tl.min(vals)
    rad = mn * (3.14159265358979323846 / 180.0)
    newv = rad / reduction_ratio
    one = tl.arange(0, 1)
    v1 = tl.broadcast_to(newv, (1,))
    tl.store(Out + one, v1)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.reshape(-1)
        N = x.numel()
        BLOCK_SIZE = 128
        Out = torch.empty(1, dtype=x.dtype, device=x.device)
        _min_scalar_kernel[(1,)](x, Out, N, self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return Out
