import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(inp1, inp2, out,
                       L1, L2,
                       s1, s2, so,
                       O1, O2,
                       BLOCK_L: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1)
    offs = j * BLOCK_L + tl.arange(0, BLOCK_L)
    m1 = offs < L1
    m2 = offs < L2

    # base offset (element-wise) for this row in each tensor
    b1 = r * s1
    b2 = r * s2
    bO = r * so

    # scalar running prefix: total sum of every fully-covered block before j
    c1 = tl.zeros((), dtype=inp1.dtype.element_ty)
    c2 = tl.zeros((), dtype=inp2.dtype.element_ty)
    for k in range(0, j * BLOCK_L, BLOCK_L):
        kk = k + tl.arange(0, BLOCK_L)
        c1 += tl.sum(tl.load(inp1 + b1 + kk, mask=kk < L1, other=0.0))
        c2 += tl.sum(tl.load(inp2 + b2 + kk, mask=kk < L2, other=0.0))

    x1 = tl.load(inp1 + b1 + offs, mask=m1, other=0.0)
    x2 = tl.load(inp2 + b2 + offs, mask=m2, other=0.0)
    tl.store(out + bO + offs, c1 + tl.cumsum(x1, 0), mask=m1)
    tl.store(out + bO + O1 + offs, c2 + tl.cumsum(x2, 0), mask=m2)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.num_features = num_features

    def forward(self, input1, input2):
        shp1 = input1.shape
        shp2 = input2.shape
        d = self.dim
        nd1 = input1.dim()
        nd2 = input2.dim()

        L1 = shp1[d]
        L2 = shp2[d]

        # element-wise stride of the cumsum/concat dim (contiguous)
        s1 = 1
        s2 = 1
        for i in range(d + 1, nd1):
            s1 *= shp1[i]
        for i in range(d + 1, nd2):
            s2 *= shp2[i]

        # rows = product of all dims except the cumsum dim
        R1 = 1
        R2 = 1
        for i in range(nd1):
            if i != d:
                R1 *= shp1[i]
        for i in range(nd2):
            if i != d:
                R2 *= shp2[i]

        R = max(R1, R2)
        so = R1 * R2  # out row stride: full (R1 x R2) plane

        inp1 = input1.contiguous()
        inp2 = input2.contiguous()

        out_shape = list(shp1)
        out_shape[d] = L1 + L2
        out = torch.empty(out_shape, dtype=input1.dtype, device=input1.device)

        BLOCK_L = triton.next_power_of_2(max(L1, L2))
        nblk = (L1 + L2 + BLOCK_L - 1) // BLOCK_L
        _cumsum_cat_kernel[(R, nblk)](
            inp1, inp2, out,
            L1, L2, s1, s2, so,
            L1, L1,
            BLOCK_L=BLOCK_L,
        )
        return out
