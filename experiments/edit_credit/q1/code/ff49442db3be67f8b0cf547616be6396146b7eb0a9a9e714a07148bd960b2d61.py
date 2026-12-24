import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_scale_kernel(X, IDX, P, OUT, M, N, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    om = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mrow = om < M
    # gather dim=1: scalar column index per row, clamped so masked rows stay in bounds
    idx = tl.load(IDX + om, mask=mrow, other=0)
    xg = tl.load(X + om * N + idx, mask=mrow, other=0.0)
    p = tl.load(P + idx, mask=mrow, other=0.0)
    tl.store(OUT + om * N + idx, xg * p, mask=mrow)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        param0 = self.param_dict["param_0"].contiguous()
        BLOCK_M = 64
        grid = (triton.cdiv(M, BLOCK_M), 1)
        _gather_scale_kernel[grid](x, indices, param0, out, M, N, BLOCK_M=BLOCK_M)
        return out
