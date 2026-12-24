import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.nn.Softplus() defaults: beta=1.0, threshold=20.0
    # softplus(x) = (1/beta)*log(1+exp(beta*x)), clamped to threshold when beta*x > threshold
    bx = x  # beta == 1.0
    # log(1 + exp(x)) computed stably
    sp = tl.where(x > 20.0, x, tl.log1p(tl.exp(x)))
    # chain from reference
    sp = tl.minimum(sp, 1.0)
    sp = sp * 0.5
    sp = tl.minimum(sp, 1.0)
    sp = sp * 2.0
    tl.store(out_ptr + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_flat = x.contiguous().view(-1)
        out_flat = out.view(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_clamp_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


# Mirror reference init/test harness metadata (unused by evaluator beyond init inputs)
input_size = 1024
expansion_factor = 2.0


def get_inputs():
    return [torch.randn(64, input_size)]


def get_init_inputs():
    return [input_size, expansion_factor]
