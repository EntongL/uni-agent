import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(X, O, N, BLOCK_SIZE: tl.constexpr):
    # Compute torch.isnan(torch.acos(x)) elementwise.
    #
    # torch.acos(x) is NaN exactly when x is not in [-1, 1] (or x is NaN):
    #   - |x| <  1  -> real acos in (0, pi)
    #   - x  ==  1  -> acos = 0
    #   - x  == -1  -> acos = pi
    #   - |x| >  1  -> NaN
    #   - x  is NaN -> NaN
    #
    # tl.acos / tl.isnan / tl.libdevice are unavailable, so we compute the
    # predicate with plain fp32 ops:
    #   c   = x * x
    #   out = (c > 1.0)  OR  (x != x)
    #
    #   c > 1.0      is True for |x| > 1, False for |x| <= 1, and False for NaN.
    #   x != x       is True only when x is a non-finite value (NaN, or +/-inf);
    #                 it is False for every finite x, including exactly +/-1.
    #                 (x - x) is 0.0 for finite x and NaN for non-finite x, so
    #                 (x - x) != 0.0 is a libdevice-free NaN/non-finite predicate.
    # The two are disjoint and their union is exactly the set where acos is NaN.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for base in tl.range(pid, N, npg):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        c = x * x
        out = (c > 1.0) | ((x - x) != 0.0)
        b = tl.where(out, 1, 0).to(tl.int8)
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
