import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x1_ptr, w1_ptr, out_ptr, N1: tl.constexpr, N2: tl.constexpr, BLOCK: tl.constexpr):
    offs1 = tl.arange(0, BLOCK)
    mask1 = offs1 < N1
    x1 = tl.load(x1_ptr + offs1, mask=mask1, other=0.0)
    w1 = tl.load(w1_ptr + offs1, mask=mask1, other=0.0)
    res1 = tl.where(x1 != 0, 1.0, tl.where(w1 != 0, 1.0, 0.0))
    tl.store(out_ptr + offs1, res1, mask=mask1)
    offs2 = tl.arange(0, BLOCK)
    mask2 = offs2 < N2
    x2 = tl.load(x1_ptr + N1 + offs2, mask=mask2, other=0.0)
    w2 = tl.load(w1_ptr + N1 + offs2, mask=mask2, other=0.0)
    res2 = x2 - w2
    tl.store(out_ptr + N1 + offs2, res2, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))
        self.in_features_1 = in_features_1
        self.in_features_2 = in_features_2

    def forward(self, x1, x2):
        x1_flat = x1.reshape(-1).contiguous()
        x2_flat = x2.reshape(-1).contiguous()
        w1_flat = self.weight_1.reshape(-1).contiguous()
        w2_flat = self.weight_2.reshape(-1).contiguous()
        x = torch.cat([x1_flat, x2_flat])
        w = torch.cat([w1_flat, w2_flat])
        out = torch.empty(x1.numel() + x2.numel(), device=x1.device, dtype=torch.float32)
        n1 = x1_flat.numel()
        n2 = x2_flat.numel()
        BLOCK = max(n1, n2)
        _logical_or_kernel[(1,)](x, w, out, n1, n2, BLOCK=BLOCK)
        r1 = out[:n1].reshape(x1.shape)
        r2 = out[n1:].reshape(x2.shape)
        return r1, r2
