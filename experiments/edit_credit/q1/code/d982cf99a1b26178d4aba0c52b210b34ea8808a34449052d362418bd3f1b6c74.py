import torch
import torch.nn as nn
import triton
import triton.language as tl


# AvgPool2d(kernel_size=2, stride=2) over ReLU(x), input NCHW with fixed H=4, W=4, C=1
# output O[n, c, i, j] = 0.25 * sum_{di,dj in 0..1} relu(X[n, c, 2*i+di, 2*j+dj])
# H_out = (H - k) // s + 1 = 2, W_out = 2.


@triton.jit
def _relu_avgpool2d_kernel(
    x_ptr,
    out_ptr,
    N, C, H, W,   # input spatial/channel dims
    Ho, Wo,       # output spatial dims
    KS,           # kernel size (=2), also stride
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    ci = tl.program_id(1)
    hi = tl.program_id(2)
    wi = tl.program_id(3)

    cb = ci * BLOCK_C + tl.arange(0, BLOCK_C)
    hb = hi * BLOCK_H + tl.arange(0, BLOCK_H)
    wb = wi * BLOCK_W + tl.arange(0, BLOCK_W)

    c_mask = cb < C
    h_mask = hb < Ho
    w_mask = wb < Wo

    acc = tl.zeros((BLOCK_C, BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    for di in tl.static_range(KS):
        for dj in tl.static_range(KS):
            in_h = 2 * hb + di
            in_w = 2 * wb + dj
            in_valid = (in_h < H) & (in_w < W)
            vmask = (c_mask[:, None, None] & in_valid[None, :, None] & w_mask[None, None, :])
            # pointer offset: n*C*H*W + c*H*W + ih*W + iw
            ptr = x_ptr + n * C * H * W + cb[:, None, None] * H * W + in_h[None, :, None] * W + in_w[None, None, :]
            val = tl.load(ptr, mask=vmask, other=0.0)
            val = tl.maximum(val, 0.0)
            acc += tl.where(vmask, val, 0.0)

    denom = KS * KS
    acc = acc / denom

    optr = out_ptr + n * C * H * Wo + cb[:, None, None] * H * Wo + hb[None, :, None] * Wo + wb[None, None, :]
    omask = c_mask[:, None, None] & h_mask[None, :, None] & w_mask[None, None, :]
    tl.store(optr, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        KS = 2
        Ho = (H - KS) // 2 + 1
        Wo = (W - KS) // 2 + 1
        out = torch.empty((N, C, Ho, Wo), device=x.device, dtype=x.dtype)

        # Fixed small block tiles; grid programs well below limits.
        BC = max(1, triton.next_power_of_2(C))
        BH = max(1, triton.next_power_of_2(Ho))
        BW = max(1, triton.next_power_of_2(Wo))

        grid = (N, triton.cdiv(C, BC), triton.cdiv(Ho, BH), triton.cdiv(Wo, BW))
        _relu_avgpool2d_kernel[grid](
            x, out,
            N, C, H, W, Ho, Wo, KS,
            BLOCK_C=BC, BLOCK_H=BH, BLOCK_W=BW,
        )
        return out
