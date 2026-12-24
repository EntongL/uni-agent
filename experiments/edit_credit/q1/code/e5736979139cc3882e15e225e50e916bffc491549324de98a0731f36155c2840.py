import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(X, W, OUT, K, W4):
    pid = tl.program_id(0)
    idx = tl.arange(0, 1) + pid
    # x2d contiguous flat: index -> m*C*K + c*K + k  (m=(i//(C*K)), c=((i//K)%C), k=(i%K))
    i = idx
    c = (i // K) % W4
    k = i % K
    a = tl.load(W + c)
    x = tl.load(X + i)
    ex = tl.exp(2.0 * x)
    t = (ex - 1.0) / (ex + 1.0)
    y = tl.where(t >= 0, t, a * t)
    tl.store(OUT + i, y)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        C = shape[1]
        K = shape[-1]
        x2d = x.view(-1, C, K)
        n = x2d.numel()
        out = torch.empty_like(x2d)
        grid = (n,)
        _tanh_prelu_kernel[grid](x2d, self.prelu.weight, out, K, C)
        return out.view(shape)
