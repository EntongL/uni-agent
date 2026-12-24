import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, IDX, P, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # IDX has shape (M, 1) in row-major, so its storage row stride is 1 (last col).
    idx = tl.load(IDX + row * 1 + offs, mask=mask, other=0)
    xval = tl.load(X + row * N + idx, mask=mask, other=0.0)
    pval = tl.load(P + offs, mask=mask, other=0.0)
    res = xval * pval
    tl.store(OUT + row * N + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        idx = indices.contiguous()
        idx1 = idx.view(-1)  # length M, one column index per row
        param = self.param_dict["param_0"]  # shape (1, N)
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _gather_mul_kernel[(M,)](x, idx1, param, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
