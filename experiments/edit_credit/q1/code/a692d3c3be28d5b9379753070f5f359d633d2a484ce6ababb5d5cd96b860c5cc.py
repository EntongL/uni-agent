import torch
import triton
import triton.language as tl


@triton.jit
def _neg_nan_to_num_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    neg = -x
    is_nan = tl.math.isnan(neg)
    is_posinf = tl.math.isposinf(neg)
    is_neginf = tl.math.isneginf(neg)
    fmax = tl.cast(3.4028234663852886e38, neg.dtype)
    out = tl.where(is_nan, tl.cast(0.0, neg.dtype), neg)
    out = tl.where(is_posinf, fmax, out)
    out = tl.where(is_neginf, -fmax, out)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_nan_to_num_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
