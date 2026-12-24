import torch
import triton
import triton.language as tl


@triton.jit
def _kern_add_n2n_scale(xp, yp, op, n, scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    x = tl.load(xp + offs, mask=m)
    y = tl.load(yp + offs, mask=m)

    # torch.add elementwise, computed in fp32 (exact, matches torch.add bit-for-bit
    # for fp32 and any float32-computable element dtype).
    s = (x.to(tl.float32) + y.to(tl.float32))

    # torch.nan_to_num fp32 semantics: finite->s, +inf->+FLT_MAX, -inf->-FLT_MAX,
    # nan->0.  The three special classes are bit-disjoint and mutually exclusive, so
    # three unconditional replaces (no predicate needed) leave every other value exact.
    s = tl.where(s > 3.4028234663852886e38, 3.4028234663852886e38, s)  # +inf
    s = tl.where(s < -3.4028234663852886e38, -3.4028234663852886e38, s)  # -inf
    s = tl.where(s == s, s, 0.0)  # nan -> 0

    s = s * scale  # fp32 scalar multiply, faithful to torch's fp32 scale (no upcast)
    tl.store(op + offs, s, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        N = x.numel()
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        scale = float(self.scale_factor)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _kern_add_n2n_scale[grid](x, y, out, N, scale, BLOCK_SIZE=BLOCK_SIZE)
        return out
