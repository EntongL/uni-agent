import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, IDX, P, OUT, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    # gather value x[row, idx[row,0]] for every column
    idx0 = tl.load(IDX + row)  # scalar
    xval = tl.load(X + row * N + idx0)  # scalar
    pval = tl.load(P + offs, mask=mask)
    out = xval * pval
    tl.store(OUT + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        p = self.param_dict["param_0"].reshape(-1)  # (N,)
        idx = indices.reshape(M).contiguous()
        BLOCK_N = triton.next_power_of_2(N)
        _gather_mul_kernel[(M,)](x, idx, p, out, N, BLOCK_N=BLOCK_N)
        return out
