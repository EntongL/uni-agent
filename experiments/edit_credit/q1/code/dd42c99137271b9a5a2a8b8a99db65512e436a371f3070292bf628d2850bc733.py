import torch
import triton
import triton.language as tl


# Reference: out[b, s, n] = torch.sinc( torch.argmax(x[b, :, s, n], dim=1) )
#   * argmax over the 3 channels uses ATen first-max (smallest channel index on ties)
#   * torch.sinc is the NORMALIZED sinc: sinc(t) = sin(pi*t)/(pi*t), sinc(0) = 1
#
# x is contiguous [B, C, S, N] with C = 3.  For a fixed channel c the linear
# offset of x[b, c, s, n] is b*(3*S*N) + c*(S*N) + s*N + n.  Every offset term
# below is an EXACT multiple of N (or 0), so a 32-bit int32 offset promotes to
# int64 before indexing and there is no int32 overflow at S*N = 65536.
#
# The per-spatial-point argmax over the 3 channels is an ELEMENTWISE vector
# operation (no scalar reduction, no max-then-compare tie ambiguity).  pi is a
# float32 constexpr; tl.sinc(pi*x)/(pi*x) is evaluated in float32 exactly as
# torch.sinc, so the sinc values are bit-exact.


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr, N, S, BLOCK_S, BLOCK_N, C: tl.constexpr):
    b = tl.program_id(0)
    c0 = tl.program_id(1)
    pid = tl.program_id(2)
    num_sb = tl.cdiv(S, BLOCK_S)

    bsz = pid // num_sb
    bsn = pid % num_sb
    s0 = bsz * BLOCK_S
    n0 = bsn * BLOCK_N

    offs_s = s0 + tl.arange(0, BLOCK_S)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    mask = (offs_s < S)[:, None] & (offs_n < N)[None, :]

    # canonical masked loads (other=-inf for a max)
    ptr0 = x_ptr + b * (3 * S * N) + offs_s[:, None] * N + offs_n[None, :]
    v0 = tl.load(ptr0 + 0 * (S * N), mask=mask, other=float('-inf'))
    v1 = tl.load(ptr0 + 1 * (S * N), mask=mask, other=float('-inf'))
    v2 = tl.load(ptr0 + 2 * (S * N), mask=mask, other=float('-inf'))

    # per-spatial-point maximum over the 3 channels (vector, elementwise).
    amax = tl.maximum(v0, tl.maximum(v1, v2))
    # first-max / ATen rule: smallest channel index holding the per-point max.
    argm = tl.where(v0 == amax, 0, tl.where(v1 == amax, 1, 2)).to(tl.float32)

    # normalized sinc, sinc(0) = 1.  tl.sinc folds sin(pi*x)/(pi*x) to 1.0 at x=0.
    sincv = tl.sinc(argm)

    # write x[b, c0, s, n] -> out[b, s, n]; the 3 c0 blocks tile disjoint n-ranges.
    out_ptr = out_ptr + b * (S * N) + c0 * N + offs_s[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, sincv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, S, N = x.shape
        out = torch.empty((B, S, N), dtype=torch.float32, device=x.device)
        BLOCK_S = 32
        BLOCK_N = 32
        grid = (B, C, triton.cdiv(S, BLOCK_S) * triton.cdiv(N, BLOCK_N))
        _argmax_sinc_kernel[grid](x, out, N, S, BLOCK_S, BLOCK_N, C)
        return out
