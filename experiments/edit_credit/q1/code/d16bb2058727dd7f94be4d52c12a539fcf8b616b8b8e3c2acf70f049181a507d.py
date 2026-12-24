import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _xor_kernel(
    bn_out_ptr, other_ptr, out_ptr, numel, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    n = tl.cdiv(numel, BLOCK)
    step = n // num_progs
    if step == 0:
        step = 1
    start = pid * step
    end = start + step
    if pid == num_progs - 1:
        end = n
    for i in range(start, end):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < numel
        v = tl.load(bn_out_ptr + off, mask=mask, other=0)
        o = tl.load(other_ptr + off, mask=mask, other=0)
        vi = v.to(tl.int32)
        oi = o.to(tl.int32)
        result = (vi ^ oi).to(tl.float32)
        tl.store(out_ptr + off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features
        self.other_shape = other_shape

    def forward(self, x):
        bn_out = self.batch_norm(x)
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 4096
        NUM_PROGS = 256

        _xor_kernel[(NUM_PROGS,)](
            bn_out, self.other, out, numel,
            BLOCK=BLOCK, num_warps=8
        )

        return out
