import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(x, w1, b1, w2, b2, out,
                M, K, N, clamp_min, clamp_max,
                BM: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, K)
    xrow = tl.load(x + row * K + offs).to(tl.float32)
    s = tl.sum(xrow * tl.load(w1 + offs * N), axis=0) + tl.load(b1)
    y = tl.maximum(s, 0.0)
    for j in range(0, K, BN):
        offs_j = j + tl.arange(0, BN)
        col = tl.load(w2 + offs_j * N + offs).to(tl.float32)
        dot = tl.sum(y * col, axis=1) + tl.load(b2 + offs_j)
        v = tl.minimum(tl.maximum(dot, clamp_min), clamp_max)
        tl.store(out + row * K + offs_j, v.to(out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        if len(args) >= 5:
            self.in_features = args[0]
            self.out_features = args[1]
            self.clamp_min = args[2]
            self.clamp_max = args[3]
            self.module_dict = args[4]
        else:
            self.in_features = kwargs.get("in_features")
            self.out_features = kwargs.get("out_features")
            self.clamp_min = kwargs.get("clamp_min")
            self.clamp_max = kwargs.get("clamp_max")
            self.module_dict = kwargs.get("module_dict")

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        lin1 = self.module_dict["linear1"]
        lin2 = self.module_dict["linear2"]
        w1 = lin1.weight.contiguous()
        b1 = lin1.bias.contiguous()
        w2 = lin2.weight.contiguous()
        b2 = lin2.bias.contiguous()
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)
        cm = float(self.clamp_min)
        cx = float(self.clamp_max)
        _fwd_kernel[(M, 1, 1)](x, w1, b1, w2, b2, out,
                               M, K, N, cm, cx,
                               BM=64, BN=128)
        return out
