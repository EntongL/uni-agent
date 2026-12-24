import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_isnan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # Faithfully reproduce the reference chain:
    #   x = torch.isneginf(x)   -> bool tensor, True only for -inf
    #   x = torch.isnan(x)      -> isnan applied to a BOOL tensor.
    # In PyTorch, isnan on a non-float (bool) dtype is defined to be False
    # everywhere (bool has no NaN), so the final result is False for every
    # element regardless of the input value.
    isneginf = (x == float("-inf"))          # bool: True only for -inf
    # isnan of a bool value is identically False (bool has no NaN).
    isnan_of_bool = isneginf & (isneginf != isneginf)  # always False
    out = isnan_of_bool
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isneginf_isnan_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
