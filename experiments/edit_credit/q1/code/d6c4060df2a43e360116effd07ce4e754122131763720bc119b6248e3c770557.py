import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _xor_kernel(
    a_ptr, b_ptr, out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    # Element-wise bitwise_xor: out = (a.int() ^ b.int()).float()
    pid = tl.program_id(0)
    for base in range(pid * BLOCK, total, 256 * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        a = tl.load(a_ptr + offs, mask=mask, other=0.0)
        b = tl.load(b_ptr + offs, mask=mask, other=0)
        result = ((a.to(tl.int32) ^ b.to(tl.int32))).to(tl.float32)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        # Use F.batch_norm for exact matching with reference BatchNorm2d
        x_normed = F.batch_norm(
            x,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            weight=self.batch_norm.weight,
            bias=self.batch_norm.bias,
            training=self.batch_norm.training,
            momentum=self.batch_norm.momentum,
            eps=self.batch_norm.eps,
        )
        out = torch.empty_like(x)
        total = x.numel()
        _xor_kernel[(256,)](
            x_normed, self.other, out,
            total,
            BLOCK=4096,
            num_warps=8,
        )
        return out
