import torch
import triton
import triton.language as tl


@triton.jit
def _cumprod_softplus_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x has shape (N, 1, 1); cumprod along dim 0 then softplus
    acc = 1.0
    for i in range(0, N):
        v = tl.load(x_ptr + i)
        acc = acc * v
        # softplus: log(1 + exp(acc))
        sp = tl.log(1.0 + tl.exp(acc))
        tl.store(out_ptr + i, sp)


class ModelNew(torch.nn.Module):
    def __init__(self, x_shape):
        super(ModelNew, self).__init__()
        self.x_shape = x_shape

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[0]
        _cumprod_softplus_kernel[(1,)](x, out, N, BLOCK=1)
        return out
