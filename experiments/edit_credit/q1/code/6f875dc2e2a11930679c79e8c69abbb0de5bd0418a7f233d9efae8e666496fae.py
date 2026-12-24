import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # IEEE-754 NaN bit pattern: exponent field all-ones AND non-zero mantissa.
    # NaN-only: never fires on +/-inf (mantissa==0) or finite values (exp!=0xFF).
    bits = x.to(tl.uint32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x007FFFFF
    isnan = (exp == 0xFF) & (mant != 0)
    # Store the boolean mask as the input's float dtype (0.0/1.0), matching the
    # reference's elementwise boolean semantics while keeping a float tensor.
    tl.store(Y + offsets, isnan.to(x.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        if n_elements == 0:
            return y
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isnan_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
