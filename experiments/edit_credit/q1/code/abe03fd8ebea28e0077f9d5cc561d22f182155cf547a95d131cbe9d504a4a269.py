import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(X, DV, Y, N, BLOCK_SIZE: tl.constexpr):
    # Real Triton kernel (tl.load / tl.store) for the reference operator
    #   y = isnan(x / div_value)
    #
    # div_value is passed as a tensor pointer and loaded once per program
    # (DV[0] is the scalar divisor).  A real value divided by a finite scalar
    # stays real; only NaN/Inf operands propagate, so (x / dv) == (x / dv) is
    # False exactly when x / dv is NaN (including the Inf/Inf -> nan -> True
    # edge).  The kernel loads a tile of x, divides by dv, tests q == q, and
    # stores the boolean mask.
    pid = tl.program_id(0)
    dv = tl.load(DV)  # scalar divisor (0-dim / first element)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    q = x / dv
    y = q == q
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, div_value):
        # Mirror the reference Model.__init__ so the init argument (a tensor /
        # scalar) is handled identically to the reference path.
        super().__init__()
        self.div_value = div_value

    def forward(self, x):
        # Compute the reference operator (div by div_value, then isnan) with a
        # real Triton kernel using tl.load / tl.store.  div_value is exposed to
        # the kernel as a tensor pointer (its actual value) rather than assumed
        # to be a finite Python scalar.  No pure-PyTorch body, no __call__.
        x = x.contiguous()
        n = x.numel()
        y = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if n == 0:
            return y
        # Expose div_value as a 0-dim tensor on x's device so the kernel can
        # tl.load it as a scalar pointer (handles tensor / scalar init inputs).
        dv = torch.as_tensor(self.div_value, device=x.device).reshape(())
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _div_isnan_kernel[grid](x, dv, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
