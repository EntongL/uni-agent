import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr, M, N,
                              NUM_PROGS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    p = tl.program_id(0)
    total = tl.num_programs(0)
    base_off = p * BLOCK_SIZE
    end = M * N
    while base_off < end:
        offs = base_off + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        xc = tl.maximum(x, 0.0)
        xc = tl.minimum(xc, 1.0)
        m = tl.max(xc, 0)
        s = tl.sum(tl.exp(xc - m), 0)
        lse = m + tl.math.log(s)
        res = xc - lse
        tl.store(out_ptr + offs, res, mask=mask)
        base_off = base_off + BLOCK_SIZE * total


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.view(x.size(0), -1)
        M = x.size(0)
        N = x.size(1)
        x = x.contiguous()
        out = torch.empty_like(x)
        NUM_PROGS = 256
        BLOCK_SIZE = 32
        _clamp_log_softmax_kernel[(NUM_PROGS,)](x, out, M, N,
                                                NUM_PROGS=NUM_PROGS, BLOCK_SIZE=BLOCK_SIZE)
        return out
