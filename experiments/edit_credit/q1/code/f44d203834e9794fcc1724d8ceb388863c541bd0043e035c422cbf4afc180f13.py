import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr,
                             M, N,
                             BLOCK_SIZE: tl.constexpr):
    # 2D only, dim1=0 dim2=1:
    #   xT = x.transpose(0,1)  -> xT[i, j] = x[j, i]
    #   out[i, j] = cumsum over t<=j of xT[i, t] = sum_{t<=j} x[t, i]
    row = tl.program_id(0)  # output row i, length N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # load column x[:, row] as 1-D vector of length N (contiguous dim0, stride M)
    ptrs = x_ptr + offs * M + row
    vals = tl.load(ptrs, mask=mask)
    c = tl.cumsum(vals, axis=0)
    # out[i, offs] contiguous in offs
    optrs = out_ptr + row * N + offs
    tl.store(optrs, c, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        if int(self.dim1) == 0 and int(self.dim2) == 1:
            BLOCK_SIZE = _next_pow2(N)
            grid = (M,)
            _transpose_cumsum_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
            return out
        # generic fallback (not expected for this episode)
        xt = torch.transpose(x, self.dim1, self.dim2)
        return torch.cumsum(xt, dim=self.dim2)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
