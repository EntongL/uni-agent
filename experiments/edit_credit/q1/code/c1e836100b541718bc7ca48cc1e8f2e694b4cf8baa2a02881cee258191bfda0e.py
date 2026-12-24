import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(
    x_ptr,
    idx_ptr,
    p_ptr,
    out_ptr,
    B,
    K,
    BLOCK_K: tl.constexpr,
):
    # Fixed grid of 256 programs; loop rows with tl.program_id / tl.num_programs.
    # result[r, c] = x[r, idx[r]] * p[0, c]
    # Avoid scalar gather: compute the selected scalar with a masked sum over the row.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_K)
    kmask = offs < K

    for r in range(pid, B, npg):
        idx = tl.load(idx_ptr + r * K).to(tl.int32)  # scalar int, cast to match offs dtype
        xrow = tl.load(x_ptr + r * K + offs, mask=kmask, other=0.0)
        pvals = tl.load(p_ptr + offs, mask=kmask, other=0.0)
        onehot = (offs == idx).to(xrow.dtype)
        sel = tl.sum(xrow * onehot)
        res = sel * pvals
        tl.store(out_ptr + r * K + offs, res, mask=kmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        B, K = x.shape
        out = torch.empty((B, K), dtype=x.dtype, device=x.device)
        param_to_use = self.param_dict["param_0"]

        BLOCK_K = 512
        grid = (256,)
        _gather_mul_kernel[grid](
            x, indices, param_to_use, out,
            B, K,
            BLOCK_K=BLOCK_K,
        )
        return out
