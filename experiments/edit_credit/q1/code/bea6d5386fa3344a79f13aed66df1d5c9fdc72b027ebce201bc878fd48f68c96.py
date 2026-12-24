import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    X,
    OUT,
    B, C, nHi, nWi, nHo, nWo,
    sx_b, sx_c, sx_h, sx_w,
    so_b, so_c, so_h, so_w,
    KS: tl.constexpr,
):
    # One program computes one output element OUT[b, c, oh, ow] by reducing the
    # exact adaptive-average-pool input window for that element, then ReLU.
    pid = tl.program_id(0)

    # flat output index layout: ((b*C + c)*nHo + oh)*nWo + ow
    ow = pid % nWo
    rem = pid // nWo
    oh = rem % nHo
    rem = rem // nHo
    c = rem % C
    b = rem // C

    # exact adaptive input edges for THIS element (correct for non-divisible too)
    ih0 = (oh * nHi) // nHo
    ih1 = ((oh + 1) * nHi) // nHo
    iw0 = (ow * nWi) // nWo
    iw1 = ((ow + 1) * nWi) // nWo

    hcnt = ih1 - ih0
    wcnt = iw1 - iw0
    cnt = (hcnt * wcnt).to(X.dtype.element_ty)

    ridx = ih0 + tl.arange(0, KS)
    cidx = iw0 + tl.arange(0, KS)
    rm = tl.arange(0, KS) < hcnt
    cm = tl.arange(0, KS) < wcnt
    m2 = rm[:, None] & cm[None, :]

    base2 = X + b * sx_b + c * sx_c + ridx[:, None] * sx_h + cidx[None, :] * sx_w
    v = tl.load(base2, mask=m2, other=0.0)
    s = tl.sum(v)
    avg = s / cnt
    r = tl.maximum(avg, tl.zeros((), dtype=X.dtype.element_ty))

    ob = OUT + b * so_b + c * so_c + oh * so_h + ow * so_w
    tl.store(ob, r)


def _next_pow2_ge(v):
    # smallest power of two >= v, v >= 1, pure integer bit ops (no min/max builtin)
    v -= 1
    v |= v >> 1
    v |= v >> 2
    v |= v >> 4
    v |= v >> 8
    v |= v >> 16
    v |= v >> 32
    return v + 1


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh = int(output_size[0])
            self.ow = int(output_size[1])
        else:
            self.oh = int(output_size)
            self.ow = int(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        oh, ow = self.oh, self.ow

        out = torch.empty((B, C, oh, ow), device=x.device, dtype=x.dtype)

        # uniform worst-case adaptive bin edge = ceil(n_in / n_out) per dim
        sh = (H + oh - 1) // oh
        sw = (W + ow - 1) // ow
        edge = sh if sh >= sw else sw
        if edge < 1:
            edge = 1
        KS = _next_pow2_ge(edge)

        total = B * C * oh * ow
        _adaptive_avgpool2d_relu_kernel[(total,)](
            x, out,
            B, C, H, W, oh, ow,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            KS=KS,
        )
        return out
