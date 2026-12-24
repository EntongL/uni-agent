import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    bn_out_ptr, other_ptr, out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)

    for off in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        bn_val = tl.load(bn_out_ptr + idx, mask=mask, other=0.0)
        other_val = tl.load(other_ptr + idx, mask=mask, other=0.0)
        bn_int = bn_val.to(tl.int32)
        other_int = other_val.to(tl.int32)
        result = (bn_int ^ other_int).to(tl.float32)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        bn_out = self.batch_norm(x)
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 4096
        grid = (256,)

        _bn_xor_kernel[grid](
            bn_out, self.other, out, total,
            BLOCK=BLOCK,
        )
        return out
