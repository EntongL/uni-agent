import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isneginf_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # Replicate float32 IEEE-754 semantics:
    #   e = exp(x)          (torch.exp -> fp32, inf->inf, -inf->0)
    #   s = sigmoid(x)      (torch.sigmoid = 1/(1+exp(-x)) -> fp32, inf->1, -inf->0)
    #   silu = x * s        (fp32; (-inf)*0 -> -inf)
    #   isneginf(silu)      (== -inf)
    e = tl.exp(x)
    e_neg = tl.exp(-x)
    one = tl.full_like(x, 1.0)
    s = one / (one + e_neg)
    silu = x * s
    out = silu == float("-inf")
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_isneginf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
