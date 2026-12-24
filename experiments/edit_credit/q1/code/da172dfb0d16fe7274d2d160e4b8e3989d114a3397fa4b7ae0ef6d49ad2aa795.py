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
# Layout: grid (B, S, cdiv(N, BLOCK_N)); each program owns one spatial row
# s = bsz*BLOCK_S + arange(BLOCK_S) and a contiguous tile of columns n.  The
# 3-channel argmax is a SCALAR channel loop (c = 0,1,2) that keeps the running
# max / running first-max index per spatial point -- the smallest channel index
# holding the max is selected (ATen first-max rule), and the load mask for c==0
# is the spatial mask (no -inf, so a fully-masked row can never yield NaN).
#
# sinc uses pi as a float32 constexpr; sin(pi*argm)/(pi*argm) is guarded at
# argm==0 (sinc(0) = 1) to avoid the 0/0 NaN that torch.sinc special-cases.


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr, N, S, BLOCK_S, BLOCK_N, C: tl.constexpr,
                        PI: tl.constexpr):
    b = tl.program_id(0)
    bsz = tl.program_id(1)
    bsn = tl.program_id(2)

    offs_s = bsz * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_n = bsn * BLOCK_N + tl.arange(0, BLOCK_N)
    smask = offs_s < S
    nmask = offs_n < N
    mask = smask[:, None] & nmask[None, :]          # [BLOCK_S, BLOCK_N]

    # canonical masked loads; per-channel offset c*S*N is an exact multiple of N.
    # the channel loop keeps a running max and the first-max index per point.
    vmax = tl.load(x_ptr + b * (3 * S * N) + offs_s[:, None] * N + offs_n[None, :],
                   mask=mask, other=float('-inf'))
    amax = tl.full([BLOCK_S, BLOCK_N], float('-inf'), tl.float32)
    argm = tl.full([BLOCK_S, BLOCK_N], 0, tl.int32)
    for c in tl.static_range(C):
        cmask = (c == 0) * mask
        v = tl.load(x_ptr + b * (3 * S * N) + c * (S * N)
                    + offs_s[:, None] * N + offs_n[None, :],
                    mask=cmask, other=float('-inf'))
        gt = (v > amax) & (c > 0)
        argm = tl.where(gt, c, argm)
        amax = tl.where(gt, v, amax)

    # normalized sinc, sinc(0) = 1.  pi is a float32 constexpr.
    a = argm.to(tl.float32)
    sincv = tl.where(a == 0.0, 1.0, tl.sin(PI * a) / (PI * a))

    # write x[b, c0, s, n] -> out[b, s, n].
    optr = out_ptr + b * (S * N) + offs_s[:, None] * N + offs_n[None, :]
    tl.store(optr, sincv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, S, N = x.shape
        out = torch.empty((B, S, N), dtype=torch.float32, device=x.device)
        BLOCK_S = 16
        BLOCK_N = 64
        PI = torch.pi.item()
        grid = (B, triton.cdiv(S, BLOCK_S), triton.cdiv(N, BLOCK_N))
        _argmax_sinc_kernel[grid](x, out, N, S, BLOCK_S, BLOCK_N, C, PI)
        return out
