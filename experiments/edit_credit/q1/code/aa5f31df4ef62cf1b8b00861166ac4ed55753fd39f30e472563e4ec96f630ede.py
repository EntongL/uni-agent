import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_fused_kernel(X, W, OUT, N, HW,
                             NUM_PROGS: tl.constexpr,
                             BLOCK_SIZE: tl.constexpr):
    # Fused tanh-PReLU elementwise kernel over a contiguous [B, C, H, W] tensor.
    #   X   : precomputed tanh(x) (bit-identical to the reference's tanh op)
    #   W   : PReLU weight, one scalar per channel, length C
    #   OUT : relu(th) + w[c] * min(th, 0), where c is the channel of element i
    # Flat offset i maps to channel c = i // HW  (HW = H*W, since [B,C,H,W] is
    # contiguous so a whole HW slab belongs to one channel).
    # Fixed grid of NUM_PROGS programs; each program strides by the program
    # count so every element is covered exactly once.
    start = tl.program_id(0) * BLOCK_SIZE
    stride = NUM_PROGS * BLOCK_SIZE
    for off in tl.range(start, N, stride):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        th = tl.load(X + offs, mask=mask)
        w = tl.load(W + (offs // HW), mask=mask)
        pos = tl.maximum(th, 0.0)
        neg = tl.minimum(th, 0.0)
        res = pos + w * neg
        tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        th = torch.tanh(x)          # identical to the reference's tanh op
        out = torch.empty_like(x)
        w = self.prelu.weight.detach().contiguous()
        N = x.numel()
        HW = x.shape[2] * x.shape[3]   # H*W (contiguous [B,C,H,W])
        BLOCK_SIZE = 1024
        NUM_PROGS = 256
        _tanh_prelu_fused_kernel[(NUM_PROGS,)](
            th.view(-1), w, out.view(-1), N, HW,
            NUM_PROGS=NUM_PROGS, BLOCK_SIZE=BLOCK_SIZE)
        return out
