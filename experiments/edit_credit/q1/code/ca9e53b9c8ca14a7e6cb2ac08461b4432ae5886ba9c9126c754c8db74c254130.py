import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, IDX, P, OUT, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_N
    offs = col + tl.arange(0, BLOCK_N)
    mask = offs < N
    idx = tl.load(IDX + row * 1 + tl.arange(0, 1), mask=mask & (tl.arange(0, 1) < 1))
    # gather value at column idx for this row
    xval = tl.load(X + row * N + idx, mask=mask & (tl.arange(0, 1) < 1))
    # param broadcast over columns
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
        p = self.param_dict["param_0"]  # shape (1, 256)
        p = p.reshape(-1)  # (N,)
        idx = indices.reshape(M, 1).contiguous()
        BLOCK_N = 64
        grid = (M, triton.cdiv(N, BLOCK_N))
        _gather_mul_kernel[grid](x, idx, p, out, M, N, BLOCK_N=BLOCK_N)
        return out
