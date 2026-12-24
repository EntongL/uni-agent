import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, Bias, Out, N, IN_F, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = N * IN_F * H * W
    # loop tiles across the whole flattened tensor, one program per pid
    step = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for off in range(pid * BLOCK, n, step * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        v = tl.load(X + idx)
        acc += tl.exp(v) / (tl.exp(v) + tl.exp(-v))
    total = tl.sum(acc)
    bval = tl.load(Bias)
    tl.store(Out + tl.arange(0, 1), total + bval)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], 1, 1, 1), device=x.device, dtype=x.dtype)
        grid = (256,)
        _tanh_sum_kernel[grid](
            x, self.bias, out,
            x.shape[0], self.in_features, x.shape[2], x.shape[3],
            BLOCK=1024,
        )
        return out
