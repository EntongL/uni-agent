import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kern(
    xp, yp,
    L, Lout,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr,
    BLK_B: tl.constexpr, BLK_C: tl.constexpr, BLK_L: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    b = (pid0 * BLK_B + tl.arange(0, BLK_B))[:, None, None]
    cv = (pid1 * BLK_C + tl.arange(0, BLK_C))[None, :, None]
    ocg = tl.arange(0, BLK_L)[None, None, :]
    oc3 = ocg[None, None, :]
    ocx = tl.arange(0, BLK_C)[None, :, None]
    obv = b < tl.full((BLK_B, 1, 1), 1, tl.int32)
    cvv = cv < tl.full((1, BLK_C, 1), 1, tl.int32)
    row0 = (b * 32 + cv) * L
    acc = tl.zeros((BLK_B, BLK_C, BLK_L), dtype=xp.dtype.element_ty)
    for lo in range(0, Lout, BLK_L):
        lo3 = lo + oc3
        lox = lo + ocx
        lbv = lo3 < tl.full((1, 1, BLK_L), Lout, tl.int32)
        lbx = lox < tl.full((1, BLK_C, 1), Lout, tl.int32)
        for jt in tl.static_range(0, K):
            cc = S * lo3 + (P + jt)
            cm = (cc >= 0) & (cc < L) & lbv & obv & cvv
            xv = tl.load(xp + row0 + cc, mask=cm, other=0.0)
            r = tl.rsqrt(tl.abs(xv) + 1e-5)
            r = tl.where(cm, r, 0.0)
            acc += r
        s0 = tl.maximum(tl.minimum(S * lox + P, L - 1), 0)
        s1 = tl.maximum(tl.minimum(S * lox + P + K - 1, L - 1), 0)
        cn3 = (s1 - s0 + 1).to(xp.dtype.element_ty)
        cn3 = tl.where(lbx & cvv, cn3, 1)
        cn = tl.maximum(tl.sum(cn3, 1), 1).to(xp.dtype.element_ty)
        vv = acc / cn
        st = (b * 32 + cv) * Lout + lo3
        tl.store(yp + st, vv, mask=lbv & obv & cvv)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x.contiguous()
        xf = x0.float()
        B, C, L = xf.shape
        K, S, P = self.kernel_size, self.stride, self.padding
        Lout = (L + 2 * P - K) // S + 1
        yf = torch.empty((B, C, Lout), device=xf.device, dtype=torch.float32)
        BLK_B, BLK_C, BLK_L = 2, 4, 16
        grid = (triton.cdiv(B, BLK_B), triton.cdiv(C, BLK_C))
        _rsqrt_avgpool1d_kern[grid](xf, yf, L, Lout,
                                    K=K, S=S, P=P,
                                    BLK_B=BLK_B, BLK_C=BLK_C, BLK_L=BLK_L)
        return yf.to(x0.dtype)


def get_inputs():
    return [torch.randn(128, 32, 128)]


def get_init_inputs():
    return [3, 2, 1]
