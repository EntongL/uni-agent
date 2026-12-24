import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    # torch.acos(x) yields NaN exactly when x is outside the domain [-1, 1]
    # or when x itself is NaN. Detect that with comparisons only (no libm
    # arccosine needed), then store the boolean isnan result.
    in_domain = (x >= -1.0) & (x <= 1.0)
    isnan = ~in_domain
    tl.store(OUT + offsets, isnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_isnan_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
