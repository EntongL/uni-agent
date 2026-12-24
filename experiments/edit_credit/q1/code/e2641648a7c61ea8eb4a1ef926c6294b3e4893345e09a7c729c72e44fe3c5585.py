import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(inp1, inp2, out,
                       L1, L2, O1, O2,
                       BLOCK_L: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1)
    offs = j * BLOCK_L + tl.arange(0, BLOCK_L)
    m1 = offs < L1
    m2 = offs < L2

    o1 = r * O1
    o2 = r * O2
    base = r * (L1 + L2)

    # per-element prefix of x1 over blocks < j (cumsum only ever over one tile)
    c1 = tl.zeros((BLOCK_L,), dtype=inp1.dtype.element_ty)
    for k in range(0, j, BLOCK_L):
        kk = k + tl.arange(0, BLOCK_L)
        km1 = kk < L1
        v1 = tl.load(inp1 + o1 + kk, mask=km1, other=0.0)
        v1c = tl.cumsum(v1, 0)
        c1 += tl.sum(v1c, 0)

    # per-element prefix of x2 over blocks < j
    c2 = tl.zeros((BLOCK_L,), dtype=inp2.dtype.element_ty)
    for k in range(0, j, BLOCK_L):
        kk = k + tl.arange(0, BLOCK_L)
        km2 = kk < L2
        v2 = tl.load(inp2 + o2 + kk, mask=km2, other=0.0)
        v2c = tl.cumsum(v2, 0)
        c2 += tl.sum(v2c, 0)

    x1 = tl.load(inp1 + o1 + offs, mask=m1, other=0.0)
    x2 = tl.load(inp2 + o2 + offs, mask=m2, other=0.0)
    tl.store(out + base + offs, c1 + tl.cumsum(x1, 0), mask=m1)
    tl.store(out + base + L1 + offs, c2 + tl.cumsum(x2, 0), mask=m2)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.num_features = num_features

    def forward(self, input1, input2):
        shp1 = input1.shape
        shp2 = input2.shape
        d = self.dim

        if d == 0:
            L1, R1 = shp1[0], 1
            L2, R2 = shp2[0], 1
            for i in range(1, input1.dim()):
                R1 *= shp1[i]
            for i in range(1, input2.dim()):
                R2 *= shp2[i]
        else:
            L1 = shp1[d]
            L2 = shp2[d]
            R1 = 1
            R2 = 1
            for i in range(input1.dim()):
                if i != d:
                    R1 *= shp1[i]
            for i in range(input2.dim()):
                if i != d:
                    R2 *= shp2[i]

        R = max(R1, R2)
        inp1 = input1.contiguous()
        inp2 = input2.contiguous()

        out_shape = list(shp1)
        out_shape[d] = L1 + L2
        out = torch.empty(out_shape, dtype=input1.dtype, device=input1.device)

        BLOCK_L = triton.next_power_of_2(max(L1, L2))
        _cumsum_cat_kernel[(R, (L1 + L2) // BLOCK_L)](
            inp1, inp2, out,
            L1, L2, 1, 1,
            BLOCK_L=BLOCK_L,
        )
        return out
