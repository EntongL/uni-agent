import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_elwise_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask)
    res = vals * tl.sigmoid(vals)
    tl.store(x_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _glu_elwise_kernel[grid](x, numel, BLOCK_SIZE=BLOCK_SIZE)
        return x
