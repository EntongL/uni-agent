import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(X, Out, min_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # cuDNN library-math acos via elementwise descriptor:
    #   out = alpha * lib(x) + beta * y, lib_type=2 (ACOS), alpha=1, beta=0, y=0
    lib = tl.constexpr(2)
    alpha = tl.constexpr(1.0)
    beta = tl.constexpr(0.0)
    zero = tl.constexpr(0.0)
    yv = tl.full((BLOCK_SIZE,), zero, dtype=tl.float32)
    acosx = tl.cu_dnn.elementwise(lib, x, yv, alpha, beta)
    y = tl.maximum(acosx, min_value)
    tl.store(Out + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = float(min_value)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, self.min_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
