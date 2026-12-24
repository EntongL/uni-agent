import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats(X, Mean, Var, N, BLOCK: tl.constexpr):
    # grid: (C,)  -- one program per channel
    c = tl.program_id(0)
    base = c * N
    total = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < N
        v = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
        total += tl.sum(v)
        sq += tl.sum(v * v)
    mean = total / N
    var = sq / N - mean * mean
    tl.store(Mean + c, mean)
    tl.store(Var + c, var)


@triton.jit
def _bn_norm_store(X, Out, Mean, Var, Weight, Bias, N, OutOffset, BLOCK: tl.constexpr):
    # grid: (C, spatial_tiles)
    c = tl.program_id(0)
    tile = tl.program_id(1)
    base = c * N
    mean = tl.load(Mean + c)
    var = tl.load(Var + c)
    rstd = tl.rsqrt(var + 1e-5)
    wt = tl.load(Weight + c)
    bt = tl.load(Bias + c)
    off = tile * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    v = tl.load(X + base + off, mask=mask, other=0.0).to(tl.float32)
    y = (v - mean) * rstd * wt + bt
    tl.store(Out + OutOffset + (c * N) + off, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        c1 = self.num_features1
        c2 = self.num_features2
        B, _, H, W = x1.shape
        N = H * W
        dev = x1.device

        out = torch.empty((B, c1 + c2, H, W), device=dev, dtype=x1.dtype)

        training = self.bn1.training
        BLOCK = 1024
        spatial_tiles = (N + BLOCK - 1) // BLOCK

        if training:
            mean1 = torch.empty(c1, device=dev, dtype=torch.float32)
            var1 = torch.empty(c1, device=dev, dtype=torch.float32)
            mean2 = torch.empty(c2, device=dev, dtype=torch.float32)
            var2 = torch.empty(c2, device=dev, dtype=torch.float32)
            _bn_stats[(c1,)](x1, mean1, var1, N, BLOCK=BLOCK)
            _bn_stats[(c2,)](x2, mean2, var2, N, BLOCK=BLOCK)
            _bn_norm_store[(c1, spatial_tiles)](
                x1, out, mean1, var1,
                self.bn1.weight, self.bn1.bias, N, 0, BLOCK=BLOCK)
            _bn_norm_store[(c2, spatial_tiles)](
                x2, out, mean2, var2,
                self.bn2.weight, self.bn2.bias, N, c1 * N, BLOCK=BLOCK)
        else:
            _bn_norm_store[(c1, spatial_tiles)](
                x1, out, self.bn1.running_mean, self.bn1.running_var,
                self.bn1.weight, self.bn1.bias, N, 0, BLOCK=BLOCK)
            _bn_norm_store[(c2, spatial_tiles)](
                x2, out, self.bn2.running_mean, self.bn2.running_var,
                self.bn2.weight, self.bn2.bias, N, c1 * N, BLOCK=BLOCK)
        return out
