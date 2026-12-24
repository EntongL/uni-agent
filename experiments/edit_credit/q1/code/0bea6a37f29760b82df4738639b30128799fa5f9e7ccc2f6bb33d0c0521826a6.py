import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_stack_elem_kernel(
    Xp, Outp,
    B, S1, S2, S3,
    dim,
    OD0,
    MAXRED: tl.constexpr,
):
    # Output element (r, i, j, k), r in [0,OD0), i in [0,S1), j in [0,S2), k in [0,S3)
    r = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)
    k = tl.program_id(3)

    b = r % B
    d = r % 3
    # broadcast mesh value g_d[i,j,k]: d==0 -> i, d==1 -> j, d==2 -> k
    g = i
    if d == 1:
        g = j
    if d == 2:
        g = k

    # cumsum of x along `dim`, evaluated at the element (b, i, j, k)
    # x index layout (B, S1, S2, S3): addr = ((a0*B... ) )  x[a0,a1,a2,a3]
    #   = ((a0*S1 + a1)*S2 + a2)*S3 + a3
    s1 = S1
    s2 = S2
    s3 = S3
    base123 = (i * s2 + j) * s3 + k  # a1=i, a2=j, a3=k
    base012 = (b * s1 + i) * s2 + j  # a0=b,a1=i,a2=j
    base013 = (b * s1 + i) * s2 + k  # placeholder
    base01 = b * s1 + i              # a0=b,a1=i
    base0 = b

    acc = tl.zeros((1,), dtype=Xp.dtype.element_ty)
    if dim == 0:
        # sum over a0 from 0..b, others fixed (i,j,k)
        idx = tl.arange(0, MAXRED)
        for a0 in range(b + 1):
            v = tl.load(Xp + ((a0 * s1 + i) * s2 + j) * s3 + k)
            acc += v
    elif dim == 1:
        # sum over a1 from 0..i, a0=b fixed, a2=j,a3=k
        for a1 in range(i + 1):
            v = tl.load(Xp + ((b * s1 + a1) * s2 + j) * s3 + k)
            acc += v
    elif dim == 2:
        # sum over a2 from 0..j, a0=b,a1=i fixed, a3=k
        for a2 in range(j + 1):
            v = tl.load(Xp + ((b * s1 + i) * s2 + a2) * s3 + k)
            acc += v
    else:
        # dim == 3 : sum over a3 from 0..k, a0=b,a1=i,a2=j fixed
        for a3 in range(k + 1):
            v = tl.load(Xp + ((b * s1 + i) * s2 + j) * s3 + a3)
            acc += v

    val = acc + tl.full((1,), g, dtype=Xp.dtype.element_ty)
    # out layout (OD0, S1, S2, S3)
    oaddr = ((r * s1 + i) * s2 + j) * s3 + k
    tl.store(Outp + oaddr, val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        shape = list(x.shape)
        # reference is 4D (B, S1, S2, S3)
        B = shape[0]
        s1 = shape[1]
        s2 = shape[2]
        s3 = shape[3]
        dim = self.dim

        # output dim0 = broadcast of B and 3
        OD0 = max(B, 3)

        x = x.contiguous()
        out = torch.empty((OD0, s1, s2, s3), dtype=x.dtype, device=x.device)

        maxred = max(B, s1, s2, s3)
        MAXRED = max(16, triton.next_power_of_2(maxred))

        grid = (OD0, s1, s2, s3)
        _cumsum_stack_elem_kernel[grid](
            x, out, B, s1, s2, s3, dim, OD0, MAXRED=MAXRED,
        )
        return out
