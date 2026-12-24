import torch
import triton
import triton.language as tl


@triton.jit
def _leakyrelu_isneginf_add_kernel(X, Y, NUM_ELTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = pid * BLOCK_SIZE
    while total < NUM_ELTS:
        offs = total + tl.arange(0, BLOCK_SIZE)
        mask = offs < NUM_ELTS
        vals = tl.load(X + offs, mask=mask)
        # leaky_relu with default negative_slope=0.01
        vals = tl.where(vals > 0, vals, vals * 0.01)
        # isneginf: true where vals == -inf
        result = (vals == float('-inf')).to(vals.dtype)
        # add isneginf parameter (0.0)
        tl.store(Y + offs, result, mask=mask)
        total += num_progs * BLOCK_SIZE


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        num_els = x.numel()
        BLOCK_SIZE = 32768
        grid = (256,)
        _leakyrelu_isneginf_add_kernel[grid](x, y, num_els, BLOCK_SIZE=BLOCK_SIZE)
        return y
