import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(
    x_ptr, y_ptr,
    N, R, D,
    L0, L1, L2, L3, L4, L5,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    prod_all = L0 * L1 * L2 * L3 * L4 * L5
    if D == 0:
        LD = L0
    elif D == 1:
        LD = L1
    elif D == 2:
        LD = L2
    elif D == 3:
        LD = L3
    elif D == 4:
        LD = L4
    else:
        LD = L5
    KD = prod_all // LD
    i_d = offs // KD
    k = offs % KD

    s1 = L0
    s2 = L0 * L1
    s3 = L0 * L1 * L2
    s4 = L0 * L1 * L2 * L3
    s5 = L0 * L1 * L2 * L3 * L4

    kk = k
    i0 = kk % L0
    kk = kk // L0
    i1 = kk % L1
    kk = kk // L1
    i2 = kk % L2
    kk = kk // L2
    i3 = kk % L3
    kk = kk // L3
    i4 = kk % L4
    kk = kk // L4
    i5 = kk % L5

    if D == 1:
        xflat = i0 + (i_d // R) * s1 + i2 * s2 + i3 * s3 + i4 * s4 + i5 * s5
        yflat = i0 + i_d * s1 + i2 * s2 + i3 * s3 + i4 * s4 + i5 * s5
    elif D == 2:
        xflat = i0 + i1 * s1 + (i_d // R) * s2 + i3 * s3 + i4 * s4 + i5 * s5
        yflat = i0 + i1 * s1 + i_d * s2 + i3 * s3 + i4 * s4 + i5 * s5
    elif D == 3:
        xflat = i0 + i1 * s1 + i2 * s2 + (i_d // R) * s3 + i4 * s4 + i5 * s5
        yflat = i0 + i1 * s1 + i2 * s2 + i_d * s3 + i4 * s4 + i5 * s5
    elif D == 4:
        xflat = i0 + i1 * s1 + i2 * s2 + i3 * s3 + (i_d // R) * s4 + i5 * s5
        yflat = i0 + i1 * s1 + i2 * s2 + i3 * s3 + i_d * s4 + i5 * s5
    elif D == 5:
        xflat = i0 + i1 * s1 + i2 * s2 + i3 * s3 + i4 * s4 + (i_d // R) * s5
        yflat = i0 + i1 * s1 + i2 * s2 + i3 * s3 + i4 * s4 + i_d * s5
    else:
        # D == 0: dim0 is fastest; k = i0 + (L0 * (i1 + L1*(i2 + L2*(i3 + L3*(i4 + L4*i5)))))
        xflat = (i_d // R) + i1 * s1 + i2 * s2 + i3 * s3 + i4 * s4 + i5 * s5
        yflat = i_d + i1 * s1 + i2 * s2 + i3 * s3 + i4 * s4 + i5 * s5

    val = tl.load(x_ptr + xflat, mask=mask)
    outv = val
    for rr in tl.static_range(R):
        if rr > 0:
            outv = tl.maximum(outv, val)
    tl.store(y_ptr + yflat, outv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        R = self.repeat_interleave_repeats
        D = self.sort_dim
        shape = list(x.shape)
        L0, L1, L2, L3, L4, L5 = shape[0], shape[1], shape[2], shape[3], shape[4], shape[5]
        prod_all = L0 * L1 * L2 * L3 * L4 * L5
        LD = shape[D]
        N = prod_all // LD
        yshape = list(shape)
        yshape[D] = R * LD
        y = torch.empty(yshape, device=x.device, dtype=x.dtype)

        BLOCK = 64
        grid = (triton.cdiv(N, BLOCK),)
        _ri_sort_kernel[grid](
            x, y, N, R, D,
            L0, L1, L2, L3, L4, L5,
            BLOCK=BLOCK,
        )
        return y
