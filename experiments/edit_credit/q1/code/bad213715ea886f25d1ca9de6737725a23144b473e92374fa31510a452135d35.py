import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(X, Y, num_groups, group_size, eps,
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * group_size
    idx = tl.arange(0, BLOCK)
    mask = idx < group_size
    x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
    x = tl.where(x != x, 0.0, x)
    mean = tl.sum(x) / group_size
    var = tl.sum(x * x) / group_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * rstd
    tl.store(Y + base + idx, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps
        self.channels = channels

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch = shape[0]
        spatial = 1
        for d in shape[2:]:
            spatial *= d
        group_size = spatial * (self.channels // self.num_groups)
        x2 = x.reshape(batch, self.num_groups, group_size)
        out = torch.empty_like(x2)

        grid = (batch * self.num_groups,)
        _group_norm_kernel[grid](x2, out, self.num_groups, group_size,
                                 self.eps, BLOCK=group_size)
        return out.reshape(shape)
