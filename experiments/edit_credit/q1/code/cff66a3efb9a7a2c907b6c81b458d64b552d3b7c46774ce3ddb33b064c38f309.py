import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kernel(
    x_ptr, y_ptr,
    B, C, L, Lout,
    BLK_B: tl.constexpr, BLK_C: tl.constexpr, BLK_L: tl.constexpr,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr,
):
    b0 = tl.program_id(0) * BLK_B
    c0 = tl.program_id(1) * BLK_C
    rb = b0 + tl.arange(0, BLK_B)
    rc = c0 + tl.arange(0, BLK_C)
    rbv = rb < B
    rcb = rc < C
    b3 = rbv[:, None, None]
    cb = rcb[None, :, None]
    rb3 = rb[:, None, None]
    rc3 = rc[None, :, None]
    for lo in range(0, Lout, BLK_L):
        ocg = lo + tl.arange(0, BLK_L)
        lbv = ocg < Lout
        lb3 = lbv[None, None, :]
        lo3 = ocg[None, None, :]
        lo_s = ocg[:, None, :]
        base0 = (rb3 * C + rc3) * L
        for jt in tl.static_range(0, K):
            c = S * lo_s + P + jt
            cmask = (c >= 0) & (c < L) & lb3 & b3 & cb
            x = tl.load(x_ptr + base0 + c, mask=cmask, other=0.0)
            r = tl.rsqrt(tl.abs(x) + 1e-5)
            if jt == 0:
                acc = tl.where(cmask, r, 0.0)
            else:
                acc += tl.where(cmask, r, 0.0)
        s0 = tl.minimum(S * lo_s + P, L - 1)
        s1 = tl.minimum(S * lo_s + P + K - 1, L - 1)
        s0 = tl.maximum(s0, 0)
        s1 = tl.maximum(s1, 0)
        cnt = (s1 - s0 + 1).to(x.dtype.element_ty)
        yv = acc / cnt
        tl.store(y_ptr + (rb3 * C + rc3) * Lout + lo3, yv, mask=lb3 & b3 & cb)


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
        BLK_B, BLK_C, BLK_L = 1, 1, 32
        grid = (triton.cdiv(B, BLK_B), triton.cdiv(C, BLK_C))
        _rsqrt_avgpool1d_kernel[grid](xf, yf, B, C, L, Lout,
                                      BLK_B=BLK_B, BLK_C=BLK_C, BLK_L=BLK_L,
                                      K=K, S=S, P=P)
        return yf.to(x0.dtype)


def get_inputs():
    return [torch.randn(128, 32, 128)]


def get_init_inputs():
    return [3, 2, 1]
