import torch
import triton
import triton.language as tl


@triton.jit
def _log2_rem_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < n
    xf = tl.load(x_ptr + off, mask=mask).to(tl.float32)
    # torch.log2(float32) computes log2f(x) in float32 (C++ double-promotion elided; IEEE fma contraction
    # yields the same float32 rounding), so tl.math.log2(xf) == reference log2(x) bit-exactly.
    ld = tl.math.log2(xf)
    # remainder(log2(x), 2) == IEEE fmod(ld, 2) == ld - 2*floor(ld/2)  (ld finite positive).
    r = ld - 2.0 * tl.floor(ld / 2.0)
    tl.store(out_ptr + off, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        orig_dtype = x.dtype
        xf = x.reshape(-1).to(torch.float32).contiguous()
        n = xf.numel()
        if n == 0:
            return torch.empty(0, dtype=orig_dtype, device=x.device).reshape(orig_shape)
        out = torch.empty_like(xf)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log2_rem_kernel[grid](xf, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape).to(orig_dtype)
