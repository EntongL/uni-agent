import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(
    X,  # input, shape (R, C), contiguous
    Out,  # output, shape (R, C)
    R, C,
    BLOCK_C: tl.constexpr,
):
    # pid indexes a row j of the transposed matrix (which is a column of x).
    # transposed[j, k] = x[k, j]; out[j, k] = sum_{m=0..k} x[m, j]
    j = tl.program_id(0)

    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C

    # Load the whole column j of x as a 1-D vector over m.
    col = tl.load(X + offs_c * C + j, mask=mask, other=0.0)

    # Inclusive prefix sum over the vector.
    csum = tl.cumsum(col, axis=0)

    # out[j, k] = csum[k]; out row-major stride: out[j*C + k]
    tl.store(Out + j * C + offs_c, csum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        C_dev = x.shape[-1]
        BLOCK_C = triton.next_power_of_2(C_dev)
        # grid over number of rows of transposed (= C columns of x)
        grid = (R,)
        _transpose_cumsum_kernel[grid](x, out, R, C, BLOCK_C=BLOCK_C)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
