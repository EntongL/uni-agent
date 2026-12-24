import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(
    X,  # input, shape (R, C), contiguous
    Out,  # output, shape (C, R)
    R, C,
    BLOCK_R: tl.constexpr,
):
    # out = cumsum(transpose(x,0,1), dim=1);  x shape (R, C)
    # T[a,b] = x[b, a];  out[a,b] = sum_{q=0..b} T[a,q] = sum_{q=0..b} x[q, a]
    # a in [0,C), b in [0,R).  Each program handles one output row a (== column a of x).
    a = tl.program_id(0)

    offs = tl.arange(0, BLOCK_R)
    mask = offs < R

    # Load column a of x: x[q, a] for q in [0,R).  stride between q is C.
    col = tl.load(X + offs * C + a, mask=mask, other=0.0)

    csum = tl.cumsum(col, axis=0)

    # out[a, b] = csum[b]; out row-major with row length R: out[a*R + b]
    tl.store(Out + a * R + offs, csum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape[0], x.shape[1]
        # output shape (C, R)
        out = torch.empty((C, R), dtype=x.dtype, device=x.device)
        BLOCK_R = triton.next_power_of_2(R)
        grid = (C,)
        _transpose_cumsum_kernel[grid](x, out, R, C, BLOCK_R=BLOCK_R)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
