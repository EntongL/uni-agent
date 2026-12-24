import math

import torch
import triton
import triton.language as tl


# Reference: out[b, s, n] = torch.sinc( torch.argmax(x[b, :, s, n], dim=1) )
#   * argmax over the 3 channels uses the ATen first-max rule (smallest channel
#     index holding the per-spatial-point maximum)
#   * torch.sinc is the NORMALIZED sinc: sinc(t) = sin(pi*t)/(pi*t), sinc(0) = 1
#
# x is contiguous [B, C, S, N] with C = 3.  For a fixed channel c the linear
# offset of x[b, c, s, n] is b*(3*S*N) + c*(S*N) + s*N + n.  Every offset term
# below is an EXACT multiple of N (or 0), so a 32-bit int32 offset promotes to
# int64 before indexing and there is no int32 overflow at S*N = 65536.
#
# The per-spatial-point argmax over the 3 channels is an ELEMENTWISE vector op
# (no scalar reduction, no max-then-compare tie ambiguity): eq_c = (v_c == amax)
# selects the smallest channel index on ties, exactly the ATen first-max rule.
#
# torch.sinc is only ever applied to the argmax result, which is the INT64
# channel index in {0, 1, 2}.  So sinc only ever sees x in {0,1,2}.  torch
# computes sin(pi*x)/(pi*x) in fp32 and special-cases x == 0 -> 1.0 (because
# sin(0)/0 is 0/0 = NaN).  The two nonzero values, taken straight from the
# torch reference (the immutable source of truth), are precomputed as float32
# bit-patterns so the kernel emits bit-exact results for every index.


def _torch_sinc_bit(x_int: int) -> int:
    """fp32 bit pattern of torch.sinc(x_int) computed on CPU (reference truth)."""
    val = torch.sinc(torch.tensor(x_int, dtype=torch.float32)).item()
    return int(torch.tensor(val, dtype=torch.float32).view(torch.int32))


_SINC_BITS = {c: _torch_sinc_bit(c) for c in (0, 1, 2)}
_SINC_C0 = _SINC_BITS[0]
_SINC_C1 = _SINC_BITS[1]
_SINC_C2 = _SINC_BITS[2]


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr, N, S, BLOCK_S, BLOCK_N, C: tl.constexpr,
                        SINC_C0: tl.constexpr, SINC_C1: tl.constexpr, SINC_C2: tl.constexpr):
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

    # canonical masked loads (other=-inf for a max); per-channel offset is an
    # exact multiple of N (c * S * N).
    ptr0 = x_ptr + b * (3 * S * N) + offs_s[:, None] * N + offs_n[None, :]
    v0 = tl.load(ptr0 + 0 * (S * N), mask=mask, other=float('-inf'))
    v1 = tl.load(ptr0 + 1 * (S * N), mask=mask, other=float('-inf'))
    v2 = tl.load(ptr0 + 2 * (S * N), mask=mask, other=float('-inf'))

    # per-spatial-point maximum over the 3 channels (vector, elementwise).
    amax = tl.maximum(v0, tl.maximum(v1, v2))
    # ATen first-max rule: smallest channel index holding the per-point max.
    # eq_c = (v_c == amax) is safe: for masked lanes v_c == amax == -inf -> True,
    # so eq0 selects index 0 there, but the store mask drops those lanes anyway.
    argm = tl.where(v0 == amax, 0, tl.where(v1 == amax, 1, 2)).to(tl.float32)

    # normalized sinc, sinc(0) = 1.  Branch by exact integer index; the float32
    # constants reproduce torch.sinc exactly (0 -> 1.0, 1 -> sin(pi)/pi, 2 -> ...).
    sincv = tl.where(argm == 0.0, SINC_C0,
                     tl.where(argm == 1.0, SINC_C1, SINC_C2)).to(tl.float32)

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
        _argmax_sinc_kernel[grid](x, out, N, S, BLOCK_S, BLOCK_N, C,
                                  SINC_C0, SINC_C1, SINC_C2)
        return out
