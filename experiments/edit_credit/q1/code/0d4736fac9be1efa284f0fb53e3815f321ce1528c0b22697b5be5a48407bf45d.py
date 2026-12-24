import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _xor_kernel(
    a_ptr, b_ptr, out_ptr, numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        a = tl.load(a_ptr + idx, mask=mask, other=0).to(tl.int32)
        b = tl.load(b_ptr + idx, mask=mask, other=0).to(tl.int32)
        res = a ^ b
        tl.store(out_ptr + idx, res.to(tl.float32), mask=mask)


def _xor_forward(a, b):
    out = torch.empty_like(a)
    numel = a.numel()
    grid = (256,)
    _xor_kernel[grid](a, b, out, numel, BLOCK=4096)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = self.batch_norm(x)
        return _xor_forward(x, self.other)
