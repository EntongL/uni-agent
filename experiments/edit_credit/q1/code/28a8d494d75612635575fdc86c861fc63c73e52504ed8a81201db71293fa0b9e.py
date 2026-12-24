import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_relu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # acos(x) = integral from x to 1 of dt / sqrt(1 - t^2)
    # Gauss-Legendre quadrature on [x, 1] with 16 nodes.
    # Nodes/weights for the standard [-1, 1] interval, mapped to [x, 1].
    # t_i = 0.5*(1 + x) + 0.5*(1 - x) * z_i ; dt = 0.5*(1 - x)
    half = 0.5 * (1.0 - xc)
    mid = 0.5 * (1.0 + xc)
    # 16-point Gauss-Legendre nodes z and weights w on [-1, 1]
    z0 = 0.9894009349936997
    z1 = 0.9453087464503215
    z2 = 0.8656312023878171
    z3 = 0.7533821996857531
    z4 = 0.6118970689952227
    z5 = 0.4458975132296188
    z6 = 0.2616078102490318
    z7 = 0.0666713443086881
    w0 = 0.0198431485327111
    w1 = 0.0396825397615812
    w2 = 0.0586087235533685
    w3 = 0.0761000252397104
    w4 = 0.0915173516777627
    w5 = 0.1044156360669270
    w6 = 0.1144647864389771
    w7 = 0.1214185423872306
    inv = 1.0 / tl.sqrt(tl.maximum(1.0 - xc * xc, 1e-30))
    # sum over symmetric pairs: f(mid + half*z) + f(mid - half*z)
    t0 = mid + half * z0
    t1 = mid + half * z1
    t2 = mid + half * z2
    t3 = mid + half * z3
    t4 = mid + half * z4
    t5 = mid + half * z5
    t6 = mid + half * z6
    t7 = mid + half * z7
    f0 = 1.0 / tl.sqrt(tl.maximum(1.0 - t0 * t0, 1e-30))
    f1 = 1.0 / tl.sqrt(tl.maximum(1.0 - t1 * t1, 1e-30))
    f2 = 1.0 / tl.sqrt(tl.maximum(1.0 - t2 * t2, 1e-30))
    f3 = 1.0 / tl.sqrt(tl.maximum(1.0 - t3 * t3, 1e-30))
    f4 = 1.0 / tl.sqrt(tl.maximum(1.0 - t4 * t4, 1e-30))
    f5 = 1.0 / tl.sqrt(tl.maximum(1.0 - t5 * t5, 1e-30))
    f6 = 1.0 / tl.sqrt(tl.maximum(1.0 - t6 * t6, 1e-30))
    f7 = 1.0 / tl.sqrt(tl.maximum(1.0 - t7 * t7, 1e-30))
    g0 = 1.0 / tl.sqrt(tl.maximum(1.0 - (mid - half * z0) * (mid - half * z0), 1e-30))
    g1 = 1.0 / tl.sqrt(tl.maximum(1.0 - (mid - half * z1) * (mid - half * z1), 1e-30))
    g2 = 1.0 / tl.sqrt(tl.maximum(1.0 - (mid - half * z2) * (mid - half * z2), 1e-30))
    g3 = 1.0 / tl.sqrt(tl.maximum(1.0 - (mid - half * z3) * (mid - half * z3), 1e-30))
    g4 = 1.0 / tl.sqrt(tl.maximum(1.0 - (mid - half * z4) * (mid - half * z4), 1e-30))
    g5 = 1.0 / tl.sqrt(tl.maximum(1.0 - (mid - half * z5) * (mid - half * z5), 1e-30))
    g6 = 1.0 / tl.sqrt(tl.maximum(1.0 - (mid - half * z6) * (mid - half * z6), 1e-30))
    g7 = 1.0 / tl.sqrt(tl.maximum(1.0 - (mid - half * z7) * (mid - half * z7), 1e-30))
    s = (w0 * (f0 + g0) + w1 * (f1 + g1) + w2 * (f2 + g2) + w3 * (f3 + g3) +
         w4 * (f4 + g4) + w5 * (f5 + g5) + w6 * (f6 + g6) + w7 * (f7 + g7))
    y = half * s
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _acos_relu_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
