import torch
import torch.nn as nn
import triton
import triton.language as tl


# AvgPool2d(kernel_size=2, stride=2) over ReLU(x), input NCHW.
# O[n, c, i, j] = 0.25 * sum_{di,dj in 0..1} relu(X[n, c, 2*i+di, 2*j+dj])
# Ho = (H - 2)//2 + 1, Wo = (W - 2)//2 + 1.
#
# One program handles a tile of output pixels (flattened over n,c,i,j).
# Within each program we vectorize over a BLOCK of consecutive output pixels
# and loop the 2x2 kernel window with static_range.


@triton.jit
def _relu_avgpool2d_kernel(
    x_ptr,
    out_ptr,
    C, H, W, Ho, Wo,
    C_HW,      # C*H*W  (per-n input stride)
    C_HWo,     # C*Ho*Wo (per-n output stride)
    Ho_Wo,     # Ho*Wo
    n_total_oc,  # N*C  (for n,c decomposition we instead pass flat; see below)
    KS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    total = tl.num_programs(0) * BLOCK  # not used directly

    # off indexes flattened output over [N, C, Ho, Wo] row-major.
    # We only support the reference shape family where N is folded: pass N via grid.
    # Decompose off: n = off // (C_HWo); rem = off % C_HWo
    #   c = rem // (Ho_Wo); ij = rem % (Ho_Wo)
    #   i = ij // Wo; j = ij % Wo
    n = off // C_HWo
    rem = off % C_HWo
    c = rem // Ho_Wo
    ij = rem % Ho_Wo
    i = ij // Wo
    j = ij % Wo

    base_in = n * C_HW + c * H * W
    base_out = off  # out is contiguous NCHW, off is exactly the flat out index

    valid = off < n_total_oc * Ho_Wo

    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for di in tl.static_range(KS):
        for dj in tl.static_range(KS):
            ih = 2 * i + di
            iw = 2 * j + dj
            iv = (ih < H) & (iw < W)
            ptr = base_in + ih * W + iw
            val = tl.load(x_ptr + ptr, mask=valid & iv, other=0.0)
            val = tl.maximum(val, 0.0)
            acc += tl.where(valid & iv, val, 0.0)

    acc = acc / (KS * KS)
    tl.store(out_ptr + base_out, acc, mask=valid)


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

        C_HW = C * H * W
        C_HWo = C * Ho * Wo
        Ho_Wo = Ho * Wo
        total_out = N * C_HWo

        BLOCK = 16
        # fixed grid; loop not needed for these sizes but keep single launch
        nprog = triton.cdiv(total_out, BLOCK)
        _relu_avgpool2d_kernel[(nprog,)](
            x, out,
            C, H, W, Ho, Wo,
            C_HW, C_HWo, Ho_Wo,
            N * C,
            KS=KS, BLOCK=BLOCK,
        )
        return out
