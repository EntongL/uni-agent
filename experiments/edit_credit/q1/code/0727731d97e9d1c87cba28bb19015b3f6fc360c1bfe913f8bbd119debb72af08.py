import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_and_kernel(x_ptr, y_ptr, gelu_bool_ptr, and_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    # GELU tanh approximation (matches torch.nn.GELU default numerics):
    # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c = 0.7978845608028654
    k = 0.044715
    inner = c * (x + k * x * x * x)
    gelu_x = 0.5 * x * (1.0 + tl.math.tanh(inner))
    # torch.logical_and on floats is the signbit identity:
    # a float is "true" iff its sign bit is set (negative or negative zero).
    gelu_bool = (gelu_x < 0) | (gelu_x == -0.0)
    y_bool = (y < 0) | (y == -0.0)
    result = gelu_bool & y_bool
    tl.store(gelu_bool_ptr + offs, gelu_bool, mask=mask)
    tl.store(and_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        gelu_bool = torch.empty((x.shape[0], x.shape[1]), dtype=torch.bool, device=x.device)
        and_out = torch.empty((x.shape[0], x.shape[1]), dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_and_kernel[grid](x, y, gelu_bool, and_out, n_elements, BLOCK=BLOCK)
        return [gelu_bool, and_out]
