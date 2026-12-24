import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(inp1, inp2, out,
                       N1, N2, L1, L2, D1, D2, O1, O2,
                       BLOCK_L: tl.constexpr):
    r = tl.program_id(0)
    l = tl.program_id(1)
    offs = l * BLOCK_L + tl.arange(0, BLOCK_L)
    m = offs < L1

    o1 = r * O1 + offs
    o2 = r * O2 + offs

    acc1 = 0.0
    for k in range(0, L1, BLOCK_L):
        koffs = k + tl.arange(0, BLOCK_L)
        km = koffs < L1
        x1 = tl.load(inp1 + r * O1 + koffs, mask=km, other=0.0)
        s1 = tl.cumsum(x1, 0)
        if l == 0:
            acc1 = tl.sum(x1, 0)
        else:
            acc1 = acc1 + tl.sum(x1, 0)
        if (k // BLOCK_L) == l:
            tl.store(out + o1, s1, mask=m)

    acc2 = 0.0
    for k in range(0, L2, BLOCK_L):
        koffs = k + tl.arange(0, BLOCK_L)
        km = koffs < L2
        x2 = tl.load(inp2 + r * O2 + koffs, mask=km, other=0.0)
        s2 = tl.cumsum(x2, 0)
        if l == 0:
            acc2 = tl.sum(x2, 0)
        else:
            acc2 = acc2 + tl.sum(x2, 0)
        if (k // BLOCK_L) == l:
            tl.store(out + o2, s2, mask=m)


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
            D1 = 1
            D2 = 1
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
            D1 = 1
            D2 = 1
            for i in range(d):
                D1 *= shp1[i]
            for i in range(d):
                D2 *= shp2[i]

        # output row-stride layout for each operand
        if d == 0:
            O1 = L1
            O2 = L2
        else:
            O1 = L1 * D1
            O2 = L2 * D2

        out_shape = list(shp1)
        out_shape[d] = L1 + L2
        out = torch.empty(out_shape, dtype=input1.dtype, device=input1.device)

        inp1 = input1.contiguous()
        inp2 = input2.contiguous()

        BLOCK_L = triton.next_power_of_2(max(L1, L2))
        _cumsum_cat_kernel[(R1, L1 // BLOCK_L)](
            inp1, inp2, out,
            R1, R2, L1, L2, D1, D2, O1, O2,
            BLOCK_L=BLOCK_L,
        )
        return out
