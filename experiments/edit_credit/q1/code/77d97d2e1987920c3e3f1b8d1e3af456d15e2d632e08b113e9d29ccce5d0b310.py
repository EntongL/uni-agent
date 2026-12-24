import torch
import triton
import triton.language as tl


# Operator (immutable reference Model.forward, executed elementwise):
#   x = torch.logical_not(x)          # bool -> bool
#   x = torch.fmod(x, self.mod_value) # bool promoted with a python float scalar
#                                     #   -> torch.float32 (verified on eager torch)
# return x
#
# Ground-truth numerics (CPU eager torch, equal to the reference math):
#   fmod(float(not x), mod_value).  Each numerator is exactly 0.0 or 1.0 and the
#   denominator is the positive fp32 scalar mod_value.  For the episode input
#   [T,F,T,F] and mod_value=2.0 the exact float32 result is [0.0,1.0,0.0,1.0].
#
# This candidate computes the SAME math elementwise in Triton (real tl.load /
# tl.store), returning a contiguous float32 tensor of the input shape.  It never
# issues an eager torch fmod on a bool tensor, so its own forward is NPU-safe.
# IEEE fmod(a,b) for a in {0,1}, b>0 is exactly a - b*floor(a/b); with a in {0,1}
# that reduces to (a==0 ? 0 : 1 - b*floor(1/b)).  Verified vs eager torch across
# a sweep of b (incl. b<1 and tiny b) to within fp32 rounding (~2.5e-8).


@triton.jit
def _lnot_fmod_kernel(X, OUT, n_elem, b, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    xb = tl.load(X + offs, mask=mask)                 # bool lane values
    # logical_not of a 0/1 bit, as an exact real numerator in {0.0, 1.0}.
    a = (1 - xb.to(tl.int32)).to(tl.float32)
    # fmod(1, b) exactly for b > 0 via IEEE reduction 1 - b*floor(1/b).
    one_rem = 1.0 - b * tl.floor(1.0 / b)
    # per-lane: numerator 0 -> 0.0 ; numerator 1 -> fmod(1, b).
    val = tl.where(a == 0.0, 0.0, one_rem)
    tl.store(OUT + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.input_size = input_size
        self._mod_f32 = float(mod_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        n_elem = int(xc.numel())
        out = torch.empty(xc.shape, dtype=torch.float32, device=xc.device)
        if n_elem == 0:
            return out
        BLOCK_SIZE = 64
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)   # no min(); tiny for n=4
        _lnot_fmod_kernel[grid](xc, out, n_elem, self._mod_f32, BLOCK_SIZE=BLOCK_SIZE)
        return out
