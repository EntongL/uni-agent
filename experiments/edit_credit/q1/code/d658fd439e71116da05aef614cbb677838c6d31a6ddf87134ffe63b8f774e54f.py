import torch
import torch.nn as nn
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
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_progs * BLOCK):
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
        x_normed = self.batch_norm(x)
        out = torch.empty_like(x)
        total = x.numel()
        _xor_kernel[(256,)](
            x_normed, self.other, out,
            total,
            BLOCK=4096,
            num_warps=8,
        )
        return out
