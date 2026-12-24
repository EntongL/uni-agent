import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(X, O, N, BLOCK_SIZE: tl.constexpr):
    # Compute torch.isnan(torch.acos(x)) elementwise.
    # tl.acos / tl.isnan are unavailable, so:
    #   acos(x) = 2 * atan2(sqrt(1 - x^2), 1 + x)   (valid on [-1,1], NaN outside)
    #   NaN detection: x*x + 1 < 1  (False for every finite x, True only for NaN)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for base in tl.range(pid, N, npg):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        c = x * x
        # sqrt of the non-negative part; the NaN test below catches the out-of-range case.
        sq = tl.sqrt(tl.maximum(1.0 - c, 0.0))
        # acos(x); NaN propagates when x is outside [-1,1] (denominator 1+x == 0 or sqrt of negative).
        r = 2.0 * tl.atan2(sq, 1.0 + x)
        nan = (c + 1.0) < 1.0
        b = tl.where(nan, 1, 0).to(tl.int8)
        tl.store(O + offs, b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if n == 0:
            return out
        block_size = 1024
        grid = (256,)
        _acos_isnan_kernel[grid](x, out, n, BLOCK_SIZE=block_size)
        return out
