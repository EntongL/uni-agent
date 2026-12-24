import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bitwise_xor_kernel(
    BN, Other, Out, total_elems, BLOCK: tl.constexpr,
):
    # out = (int(bn) ^ int(other)).float()
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = total_elems // num_progs
    start = pid * stride
    end = start + stride
    if pid == num_progs - 1:
        end = total_elems
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        bv = tl.load(BN + idx, mask=mask, other=0.0)
        ov = tl.load(Other + idx, mask=mask, other=0.0)
        bi = bv.to(tl.int32)
        oi = ov.to(tl.int32)
        xr = bi ^ oi
        tl.store(Out + idx, xr.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        bn_out = F.batch_norm(
            x,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.training,
            self.batch_norm.momentum,
            self.batch_norm.eps,
        ).contiguous()
        other = self.other.contiguous()
        total_elems = bn_out.numel()
        out = torch.empty_like(bn_out)
        BLOCK = 8192
        grid = (256,)
        _bitwise_xor_kernel[grid](bn_out, other, out, total_elems, BLOCK=BLOCK)
        return out
