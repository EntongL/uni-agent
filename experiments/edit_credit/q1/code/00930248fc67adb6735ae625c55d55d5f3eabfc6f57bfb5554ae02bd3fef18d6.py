import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_pow_kernel(X, OUT, n_elements, EXP_FACTOR,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # sigmoid
    sig = tl.sigmoid(x)
    # pow with scalar float exponent; base float => libdevice pow path
    res = sig ** EXP_FACTOR
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, exp_factor):
        super().__init__()
        self.input_size = input_size
        self.exp_factor = float(exp_factor)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        n_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _sigmoid_pow_kernel[(n_blocks,)](
            x, out, n_elements, self.exp_factor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
