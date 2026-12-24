import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_full(a_ptr, b_ptr, r_ptr, out_ptr, diff_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Single fused kernel: compute torch.remainder(a, b) elementwise into out,
    # store it, and (atomically) accumulate a global "any element differs from
    # r" flag. equal_result == (diff == 0) reproduces torch.equal(remainder, r).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    a = tl.load(a_ptr + offs, mask=m)
    b = tl.load(b_ptr + offs, mask=m)
    # IEEE fmod == torch.remainder for float32 here: a - b*floor(a/b)
    # reproduces torch.remainder bit-for-bit.
    x = a - b * tl.math.floor(a / b)
    tl.store(out_ptr + offs, x, mask=m)
    r = tl.load(r_ptr + offs, mask=m)
    # 1 if any in-tile element (valid lane) differs from the reference value.
    ne = tl.where(m, (x != r).to(tl.int32), 0)
    tile_diff = tl.max(ne, 0)
    if tile_diff != 0:
        tl.atomic_or(diff_ptr, 1)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        N = self.dividend.numel()
        out = torch.empty_like(self.dividend)
        diff = torch.zeros((), dtype=torch.int32, device=self.dividend.device)
        _rem_eq_full[(triton.cdiv(N, 1024),)](
            self.dividend, self.divisor, self.result, out, diff, N, BLOCK_SIZE=1024
        )
        equal_result = diff.item() == 0
        return out, equal_result
