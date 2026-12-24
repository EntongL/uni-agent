import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_all_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    # Single kernel, single launch: compute the sample standard deviation of the
    # whole tensor with Welford's online algorithm, then apply torch.all (nonzero
    # check) on the resulting scalar, all in one program.
    count = 0.0
    mean = 0.0
    m2 = 0.0

    for base in tl.range(0, numel, BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        valid = mask.to(tl.float32)

        n_new = count + tl.sum(valid)
        new_mean = (mean * count + tl.sum(v * valid)) / n_new
        delta = v - mean
        delta2 = v - new_mean
        m2 = m2 + tl.sum(delta * delta2 * valid)
        mean = new_mean
        count = n_new

    var = m2 / (count - 1.0)
    std = tl.sqrt(var)

    # torch.all over the single std value: true iff it is non-zero.
    res = std != 0.0
    tl.store(out_ptr, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.empty((), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        _std_all_kernel[(1,)](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
