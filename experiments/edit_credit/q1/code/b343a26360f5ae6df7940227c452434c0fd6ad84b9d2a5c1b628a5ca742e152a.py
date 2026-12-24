import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(X, OUT, MINV, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    # Exact identity: acos(x) = atan2(sqrt(1 - x^2), x) for x in [-1, 1].
    # atan2 handles x == 0 natively (returns +pi/2) and x == +-1 natively.
    y = tl.atan2(tl.sqrt(tl.maximum(1.0 - x * x, 0.0)), x)
    y = tl.maximum(y, MINV)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        out = torch.empty_like(x)
        x_contig = x.contiguous()
        total = x_contig.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x_contig, out, float(self.min_value), total, BLOCK_SIZE=BLOCK_SIZE)
        return out
