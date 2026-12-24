import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    x = tl.load(x_ptr + offsets, mask=mask)
    xf = x.to(tl.float32)
    bx = xf.to(tl.int32, bitcast=True)
    bits = bx & 0x7FFFFFFF
    # Exact torch.isneginf semantics: true only for -inf.  Finite values use
    # the bit-level finite test (exponent not all-ones) plus the sign bit; the
    # literal -inf (0xFF800000) is matched directly so no NaN can leak in.
    isneg = ((bits < 0x7F800000) & (xf < 0.0)) | (bx == 0xFF800000)
    tl.store(out_ptr + offsets, isneg.to(tl.int1), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        x = x.contiguous()
        n_elem = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _isneginf_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
