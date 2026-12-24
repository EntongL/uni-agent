import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(x_ptr, y_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask)

    # Softplus: beta=1.0, threshold=20.0
    # out = (1/beta) * log(1 + exp(beta*x)), clamped to threshold when beta*x > threshold
    beta = 1.0
    threshold = 20.0
    bx = beta * x
    sp = (1.0 / beta) * tl.log(1.0 + tl.exp(bx))
    sp = tl.where(bx > threshold, threshold, sp)

    # SELU: alpha=1.0507009873554805, scale=1.0507009873554805
    # out = scale * (alpha * x - exp(-alpha*x))  if x < 0 else scale * x
    alpha = 1.0507009873554805
    scale = 1.0507009873554805
    selu = tl.where(sp < 0, scale * (alpha * sp - tl.exp(-alpha * sp)), scale * sp)

    tl.store(y_ptr + offsets, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.view(-1, self.input_features)
        out = torch.empty_like(x2d)
        numel = out.numel()
        BLOCK_SIZE = 1024
        grid = triton.cdiv(numel, BLOCK_SIZE)
        _softplus_selu_kernel[(grid, 1, 1)](x2d, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)
