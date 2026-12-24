import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    # IEEE logf over float32 matches torch.log(fp32) special values exactly:
    #   logf(+inf) = +inf, logf(+-0) = -inf, logf(<0) = logf(NaN) = NaN,
    # and any finite nonzero float32 maps to a finite float32 (no overflow).
    ln = tl.math.log(x)
    ln_bits = ln.to(tl.int32, bitcast=True)
    # float32 inf has all-ones exponent field (mask 0x7F800000); mantissa free.
    result = (ln_bits & 0x7F800000) == 0x7F800000
    tl.store(Y + offs, result, mask=mask)


def _launch(x, out):
    N = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    _log_isinf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        out = torch.empty(x32.shape, dtype=torch.bool, device=x32.device)
        if x32.numel() == 0:
            return out
        _launch(x32, out)
        return out
