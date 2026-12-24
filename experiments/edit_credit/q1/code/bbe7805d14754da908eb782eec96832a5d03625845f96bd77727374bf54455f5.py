import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(X_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask)
    tl.store(X_ptr + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _clamp_kernel(X_ptr, N, cmin, cmax, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, cmin), cmax)
    tl.store(X_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.clamp_min = float(clamp_min)
        self.clamp_max = float(clamp_max)

    def forward(self, x):
        l1 = self.module_dict["linear1"]
        l2 = self.module_dict["linear2"]

        x = F.linear(x, l1.weight, l1.bias)
        n1 = x.numel()
        _relu_kernel[(triton.cdiv(n1, 1024),)](x, n1, BLOCK=1024)

        x = F.linear(x, l2.weight, l2.bias)
        n2 = x.numel()
        _clamp_kernel[(triton.cdiv(n2, 1024),)](
            x, n2, self.clamp_min, self.clamp_max, BLOCK=1024
        )
        return x
