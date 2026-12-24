import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_half_kernel(x, y, L, BLOCK_L: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_L)
    m = offs < L
    xoff = r * L + offs
    val = tl.load(x + xoff, mask=m, other=0.0)
    tl.store(y + xoff, tl.cumsum(val, 0), mask=m)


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

        _cumsum_half_kernel[(R,)](inp1, out, L1,
                                  BLOCK_L=triton.next_power_of_2(L1))
        _cumsum_half_kernel[(R,)](inp2, out, L2,
                                  BLOCK_L=triton.next_power_of_2(L2))
        return out
