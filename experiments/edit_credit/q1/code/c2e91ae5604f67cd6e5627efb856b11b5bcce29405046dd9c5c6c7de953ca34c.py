import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(inp1, inp2, out,
                       C, N,
                       BLOCK_N: tl.constexpr):
    pid_rc = tl.program_id(0)
    c = pid_rc // N
    r = pid_rc % N

    rstride = C * N
    cstride = N
    orow = r * (C * (2 * N)) + c * (2 * N)

    for n0 in range(0, N, BLOCK_N):
        nn = n0 + tl.arange(0, BLOCK_N)
        nm = nn < N
        base = rstride * r + cstride * c

        x1 = tl.load(inp1 + base + nn, mask=nm, other=0.0)
        x2 = tl.load(inp2 + base + nn, mask=nm, other=0.0)

        cs1 = tl.cumsum(x1, axis=0)
        cs2 = tl.cumsum(x2, axis=0)

        tl.store(out + orow + nn, cs1, mask=nm)
        tl.store(out + orow + N + nn, cs2, mask=nm)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.num_features = num_features

    def forward(self, input1, input2):
        shp = input1.shape
        if len(shp) == 3:
            R, C, N = shp[0], shp[1], shp[2]
        else:
            R = shp[0]
            C = 1
            N = shp[1]

        out = torch.empty((R, C, 2 * N), device=input1.device, dtype=input1.dtype)

        BN = 128
        grid = (R * C,)
        _cumsum_cat_kernel[grid](input1, input2, out, C, N, BLOCK_N=BN)
        return out
