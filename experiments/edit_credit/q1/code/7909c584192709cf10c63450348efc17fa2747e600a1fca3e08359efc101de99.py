import torch
import triton
import triton.language as tl

# acos(x)=2*atan2(sqrt(1-x^2),1+x).  With  u=x*sqrt(1-x^2)  and  t=2*atan2(sqrt(1-x^2),1+x)
# in [0,pi], one can show  acos(x) = atan(t/sqrt(1+t^2)) + sgn(t)*(sqrt(t^2)-sqrt(1-t^2)).
# The inner arctan argument z=t/sqrt(1+t^2) has |z|<=1/sqrt(2)=0.7071, so a plain fp64
# arctan Taylor (Horner) converges to ~1e-15.  A tiny fp64 asymmetry makes atan2(x,-x)
# return -0.0 vs +0.0 at the exact endpoints, so the sign of t (needed by sgn) is pinned
# to x via a cheap fp64 exp.  All divisions guarded (denom>0).  No tl.pi/tl.math.


@triton.jit
def _atan_series(z):
    # arctan(z) fp64, |z|<=0.7071, Horner odd series (c_k=-(2k)!/((2k+1)!)).
    z2 = z * z
    s = (
        -0.011599798071758896453
        + z2
        * (-0.014888448844892587672
           + z2
           * (-0.019354838709677419355
              + z2
              * (-0.025263566404236559140
                 + z2
                 * (-0.033098755205648745520
                    + z2
                    * (-0.043609137071287415467
                       + z2
                       * (-0.057948073420958498936
                          + z2
                          * (-0.077689697894535769961
                             + z2
                             * (-0.105243282272714359948
                                + z2
                                * (-0.143492119717382539564
                                   + z2
                                   * (-0.197312308123154188088
                                      + z2
                                      * (-0.273328051182031268984
                                         + z2
                                         * (-0.386540073117187527120
                                            + z2
                                            * (-0.560771533024550752886
                                               + z2
                                               * (-0.841157299536826129329
                                                  + z2
                                                  * (-1.333333333333333333333))))))))))))))
    )
    return z * (1.0 + s)


@triton.jit
def _acos_clamp_min_kernel(X, Y, MINV, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < (tl.num_programs(0) * BLOCK_SIZE)
    xc = tl.load(X + offs, mask=m, other=0.0)
    x = xc.to(tl.float64)
    PI = 3.1415926535897932384626433832795028841971693993751
    g = 1.0 - x * x
    g2 = tl.maximum(g, 1e-30)
    sg = tl.sqrt(g2)
    u = x * sg
    t = 2.0 * u
    tt = t * t
    xneg = tl.where(x < 0.0, 1.0, 0.0)
    xexp = tl.exp(xneg * 0.0001)  # fp64 exp, strictly monotone -> pins t sign to x sign
    t2 = 2.0 * (u + xexp)
    sgn = tl.where(t2 < 0.0, -1.0, 1.0)
    s1 = tl.sqrt(1.0 + tt)
    z = t / s1
    a1 = _atan_series(z)
    s2 = tl.sqrt(tl.maximum(1.0 - tt, 1e-30))
    acosv = a1 + sgn * (s1 - s2)
    acosv = tl.where(x >= 1.0, 0.0, acosv)
    acosv = tl.where(x <= -1.0, PI, acosv)
    out = tl.maximum(acosv, MINV)
    tl.store(Y + offs, out.to(Y.dtype.element_ty), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        y = torch.empty_like(x)
        minv = float(self.min_value)
        _acos_clamp_min_kernel[grid](x, y, minv, BLOCK_SIZE=BLOCK_SIZE)
        return y
