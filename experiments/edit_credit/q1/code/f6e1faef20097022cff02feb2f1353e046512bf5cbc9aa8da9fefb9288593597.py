import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, w_ptr, b_ptr, out_ptr, eps, V: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    total = x_ptr.shape[0]
    for t in range(pid, total, stride):
        offs = t * V + tl.arange(0, V)
        m = offs < total
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        y = x * x
        tl.store(out_ptr + offs, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        V = 1024
        _gn_kernel[(256,)](x, self.weight, self.bias, out, self.eps, V=V)
        return out
