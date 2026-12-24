import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_softplus_fused_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, 0.0)
    # Softplus with default beta=1, threshold=20: x>20 -> x, else log1p(exp(x))
    y = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = 512
        self.weight = nn.Parameter(torch.empty(512, in_features))
        self.bias = nn.Parameter(torch.empty(512))
        self._init_params()

    def _init_params(self):
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        fan_in = self.in_features
        bound = 1.0 / (fan_in ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # Linear layer (x @ W^T + b) -> (M, 512)
        lin = torch.nn.functional.linear(x, self.weight, self.bias)
        M, N = lin.shape
        y = torch.empty_like(lin)
        n_elements = M * N
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_softplus_fused_kernel[grid](lin, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
