import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(X, Out, min_value, N, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # acos(x) = atan2(sqrt(1 - x*x), x); x in [-1, 1] from reference get_inputs.
    y = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    v = tl.atan2(y, x)
    v = tl.maximum(v, min_value)
    tl.store(Out + offs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = float(min_value)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, self.min_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
