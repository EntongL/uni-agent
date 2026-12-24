import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    X, W, B, Out,
    C, G,
    eps,
    SPH,  # spatial height * spatial width
    BLOCK: tl.constexpr,
):
    # One program per (n, g)
    pid = tl.program_id(0)
    n = pid // G
    g = pid % G

    # group channel range: [g * C//G, (g+1) * C//G)
    cg = C // G
    c_start = g * cg
    c_end = (g + 1) * cg

    base = n * C * SPH

    # ---- first pass: mean & variance over the group's elements ----
    mean = tl.zeros((), dtype=tl.float32)
    m2 = tl.zeros((), dtype=tl.float32)
    total = 0

    for c in range(c_start, c_end):
        for off in tl.range(0, SPH, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < SPH
            ptr = base + c * SPH + idx
            v = tl.load(X + ptr, mask=mask, other=0.0).to(tl.float32)
            mean += tl.sum(v)
            m2 += tl.sum(v * v)
            total += tl.sum(mask.to(tl.float32))

    total = total.to(tl.float32)
    mean = mean / total
    var = m2 / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- second pass: normalize & scale/affine ----
    for c in range(c_start, c_end):
        w = tl.load(W + c).to(tl.float32)
        b = tl.load(B + c).to(tl.float32)
        for off in tl.range(0, SPH, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < SPH
            ptr = base + c * SPH + idx
            v = tl.load(X + ptr, mask=mask, other=0.0).to(tl.float32)
            y = (v - mean) * rstd * w + b
            tl.store(Out + ptr, y.to(Out.dtype.element_ty), mask=mask)


def _groupnorm(x, weight, bias, num_groups, eps):
    N, C, H, W = x.shape
    SPH = H * W
    out = torch.empty_like(x)
    grid = (N * num_groups,)
    _groupnorm_kernel[grid](
        x, weight, bias, out,
        C, num_groups,
        eps,
        SPH,
        BLOCK=1024,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm1 = nn.GroupNorm(num_groups, num_channels)
        self.group_norm2 = nn.GroupNorm(num_groups, num_channels)

    def forward(self, x):
        x = _groupnorm(
            x, self.group_norm1.weight, self.group_norm1.bias,
            self.group_norm1.num_groups, self.group_norm1.eps,
        )
        x = _groupnorm(
            x, self.group_norm2.weight, self.group_norm2.bias,
            self.group_norm2.num_groups, self.group_norm2.eps,
        )
        return x
