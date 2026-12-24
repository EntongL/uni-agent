import torch
import triton
import triton.language as tl


@triton.jit
def _mean_norm_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    total = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        total += tl.load(x_ptr + offs, mask=mask, other=0.0)
    mean = tl.sum(total) / N
    # fro norm of a scalar is its absolute value
    result = tl.abs(mean)
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, data_shape):
        super(ModelNew, self).__init__()
        self.data_shape = data_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(1, dtype=x.dtype, device=x.device)
        N = x.numel()
        BLOCK = 1024
        _mean_norm_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
