import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_cossim_kernel(
    X, A, OUT,
    C,
    sx_b, sx_c, sx_h, sx_w,
    so_b, so_h, so_w,
    eps,
):
    pb = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)

    xb = tl.cast(pb, tl.int64) * sx_b + tl.cast(ph, tl.int64) * sx_h + tl.cast(pw, tl.int64) * sx_w
    acc = 0.0
    for c in tl.range(0, C):
        c64 = tl.cast(c, tl.int64)
        al = tl.load(A + c64)
        xv = tl.load(X + xb + c64 * sx_c)
        yc = tl.where(xv >= 0, xv, al * xv)
        acc += yc * yc
    rS = tl.sqrt(acc + eps)
    val = acc / (rS * rS)
    ob = tl.cast(pb, tl.int64) * so_b + tl.cast(ph, tl.int64) * so_h + tl.cast(pw, tl.int64) * so_w
    tl.store(OUT + ob, val)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, alpha_init):
        super().__init__()
        self.num_parameters = int(num_parameters)
        self.alpha = nn.Parameter(
            torch.full((self.num_parameters,), float(alpha_init), dtype=torch.float32)
        )
        self._eps = 1e-8

    def forward(self, x):
        x = x.contiguous()
        dt = x.dtype
        B, C, H, W = x.shape
        alpha = self.alpha.to(dt).contiguous()
        out = torch.empty((B, H, W), device=x.device, dtype=dt)

        grid = (B, H, W)
        _prelu_cossim_kernel[grid](
            x, alpha, out,
            C,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            out.stride(0), out.stride(1), out.stride(2),
            float(self._eps),
        )
        return out
