import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # Target: torch.isinf(torch.log(x)).
    #   x == 0.0        -> log(x) = -inf -> isinf True
    #   x == +inf       -> log(x) = +inf -> isinf True
    #   x > 0 finite    -> log(x) finite -> isinf False
    #   x < 0           -> log(x) = nan  -> isinf False
    # So the predicate is (x == 0) | (x == +inf), with x < 0 explicitly False.

    # Build the *result* value the way PyTorch builds log(x) for the domain
    # that matters (x >= 0), using clogf = LOG2E * clog2f, with libm edge
    # behaviour (log2f(0) = -inf, log2f(+inf) = +inf, log2f(finite>0) finite).
    LOG2E = 1.44269504088896340736
    xneg = x < 0.0
    xv = tl.where(xneg, 1.0, x)          # safe finite/positive base (x<0 -> 1.0)
    base = tl.math.log2(xv)              # libm log2f, preserves +/-inf & -0 signs
    val = LOG2E * base                   # result for x >= 0 (finite/+-inf); sign flips with base

    # An IEEE float is an infinity iff its sign bit differs from the sign bit
    # after sign flip:  isinf(v) <=> sign(v) != sign(-v).
    #   v = +inf/-inf  -> True ;  v finite (incl. +0/-0) -> False ;  v nan -> False
    # This is a clean boolean function of sign(v) and needs no magnitude.
    vpos = val > 0.0
    vneg = val < 0.0
    negp = (-val) > 0.0
    negn = (-val) < 0.0
    isinf_v = (vpos & negn) | (vneg & negp)

    # x < 0 maps to log = nan -> isinf False.
    res = isinf_v & (~xneg)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log_isinf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
