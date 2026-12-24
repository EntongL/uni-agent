import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_kernel(X, IDX, P, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    om = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    on = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    mrow = om < M
    mcol = on < N
    # gather dim=1: per-row scalar column index
    idx = tl.load(IDX + om, mask=mrow, other=0)
    # base = full x tile, elementwise
    xfull = tl.load(X + om[:, None] * N + on[None, :], mask=mrow[:, None] & mcol[None, :], other=0.0)
    # only where on == idx[r] do we scale by param[idx[r]]; this is the gathered column
    sel = (on[None, :] == idx[:, None]) & mrow[:, None] & mcol[None, :]
    xv = tl.where(sel, xfull * tl.load(P + idx, mask=mrow, other=0.0)[:, None], xfull)
    tl.store(OUT + om[:, None] * N + on[None, :], xv, mask=mrow[:, None] & mcol[None, :])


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
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gather_kernel[grid](x, indices, param0, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
