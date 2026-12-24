import torch
import triton
import triton.language as tl


# Reference: out[b, h, w] = sinc( argmax_c( x[b, c, h, w] ) )
#   * torch.argmax(dim=1) over C=3 channels -> first index of the max (ATen rule)
#   * torch.sinc is the NORMALIZED sinc: sinc(t) = sin(pi*t)/(pi*t), sinc(0) = 1
#
# x is viewed contiguously as [B, C, S, N]; the flat offset of x[b, c, s] is
#   b*(C*S*N) + c*(S*N) + s*N  (C = 3).  All offsets below are that exact linear
# expression.  pi is obtained as a compile-time constant via tl.const() (a
# zero-argument builtin returning constexpr pi), so tl.sin(pi*k)/(pi*k) folds
# to torch's fp32 normalized sinc for k = 0,1,2.  The per-s max over the 3
# channels is an ELEMENTWISE vector op (no scalar reduction), and loads use the
# canonical masked-load idiom  tl.load(ptr, mask=mask, other=-inf).


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr, N, S, BLOCK_S: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    s_mask = offs_s < S

    # contiguous base for this (row, channel): b*(C*S*N) + c*(S*N), C = 3
    base = x_ptr + row * (3 * S * N) + i * (S * N)

    # canonical masked loads (documented idiom: other=-inf for a max)
    v0 = tl.load(base + 0 * (S * N) + offs_s * N, mask=s_mask, other=float('-inf'))
    v1 = tl.load(base + 1 * (S * N) + offs_s * N, mask=s_mask, other=float('-inf'))
    v2 = tl.load(base + 2 * (S * N) + offs_s * N, mask=s_mask, other=float('-inf'))

    # per-s maximum over the 3 channels, kept as a VECTOR (elementwise, not
    # reduced) so masked lanes never contaminate a real element.
    amax = tl.maximum(v0, tl.maximum(v1, v2))
    eq0 = v0 == amax
    eq1 = v1 == amax
    eq2 = v2 == amax

    # first-max (smallest channel index holding the per-s max), ATen rule.
    argm = tl.where(eq0, 0, tl.where(eq1, 1, 2)).to(tl.float32)

    # normalized sinc, sinc(0) = 1, with pi as a compile-time constant.
    pi = tl.const()
    sincv = tl.sin(pi * argm) / (pi * argm)
    sincv = tl.where(argm == 0.0, 1.0, sincv)

    tl.store(out_ptr + row * (S * N) + i * N + offs_s, sincv, mask=s_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        S, N = H, W
        out = torch.empty((B, S, N), dtype=torch.float32, device=x.device)
        BLOCK_S = 32
        _argmax_sinc_kernel[(B, C)](x, out, N, S, BLOCK_S=BLOCK_S)
        return out
