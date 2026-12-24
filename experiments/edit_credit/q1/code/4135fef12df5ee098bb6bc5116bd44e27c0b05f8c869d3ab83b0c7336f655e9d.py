import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(x_ptr, w_ptr, out_ptr, N, in_features,
                      BLOCK_SIZE: tl.constexpr, ITER: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * (BLOCK_SIZE * ITER)
    for it in tl.static_range(ITER):
        offs = base + it * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        col = offs % in_features
        ex = tl.exp(tl.load(x_ptr + offs, mask=mask, other=0.0))
        w = tl.load(w_ptr + col, mask=mask, other=0.0)
        # branch-free: positive part ex + negative part w*ex, summed via masks
        y = tl.where(ex > 0.0, ex, w * ex)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        # Match nn.PReLU default initialization (constant 0.25).
        self.prelu_weight = nn.Parameter(torch.full((in_features,), 0.25))
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        # Large fixed elementwise grid of 256 programs; each loops tiles of BLOCK_SIZE.
        NUM_PROG = 256
        per_prog = triton.cdiv(N, NUM_PROG)
        BLOCK_SIZE = 1024
        ITER = triton.cdiv(per_prog, BLOCK_SIZE)
        _exp_prelu_kernel[(NUM_PROG,)](x, self.prelu_weight, out, N, self.in_features,
                                       BLOCK_SIZE=BLOCK_SIZE, ITER=ITER)
        return out
