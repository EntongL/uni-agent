import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(inp1, inp2, out,
                       L1, L2,
                       s1, s2, so,
                       BLOCK_L: tl.constexpr):
    # one program per row; BLOCK_L covers the whole (L1 + L2) concat axis
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_L)
    m1 = offs < L1
    m2 = offs < L2

    base = r * so
    o1 = r * s1
    o2 = r * s2

    x1 = tl.load(inp1 + o1 + offs, mask=m1, other=0.0)
    x2 = tl.load(inp2 + o2 + offs, mask=m2, other=0.0)

    # in-axis prefix-sum via cumprod:  cumsum(x) == cumprod(exp(x))
    y1 = tl.exp(x1)
    y2 = tl.exp(x2)
    c1 = tl.log(tl.cumprod(y1, 0))
    c2 = tl.log(tl.cumprod(y2, 0))

    tl.store(out + base + offs, c1, mask=m1)
    tl.store(out + base + L1 + offs, c2, mask=m2)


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

        # element-wise stride of the cumsum/concat axis
        s1 = 1
        s2 = 1
        for i in range(d + 1, nd1):
            s1 *= shp1[i]
        for i in range(d + 1, nd2):
            s2 *= shp2[i]

        # rows = product of all dims except the cumsum/concat dim
        R1 = 1
        R2 = 1
        for i in range(nd1):
            if i != d:
                R1 *= shp1[i]
        for i in range(nd2):
            if i != d:
                R2 *= shp2[i]

        R = max(R1, R2)
        so = R1 * R2  # full contiguous row stride of the output plane

        inp1 = input1.contiguous()
        inp2 = input2.contiguous()

        out_shape = list(shp1)
        out_shape[d] = L1 + L2
        out = torch.empty(out_shape, dtype=input1.dtype, device=input1.device)

        BLOCK_L = triton.next_power_of_2(L1 + L2)
        _cumsum_cat_kernel[(R, 1)](
            inp1, inp2, out,
            L1, L2, s1, s2, so,
            BLOCK_L=BLOCK_L,
        )
        return out
