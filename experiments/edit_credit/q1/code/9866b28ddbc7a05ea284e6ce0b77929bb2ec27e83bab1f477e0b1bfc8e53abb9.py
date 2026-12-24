import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dist_cos_kernel(t1, t2, out, N: tl.constexpr):
    a = tl.load(t1 + tl.arange(0, N))
    b = tl.load(t2 + tl.arange(0, N))
    diff = a - b
    dist = tl.sqrt(tl.sum(diff * diff))
    tl.store(out, tl.cos(dist))


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self._n = tensor1_shape[0]

    def forward(self, x):
        out = torch.empty((), device=self.tensor1.device, dtype=self.tensor1.dtype)
        _dist_cos_kernel[(1,)](self.tensor1, self.tensor2, out, N=self._n)
        return out
