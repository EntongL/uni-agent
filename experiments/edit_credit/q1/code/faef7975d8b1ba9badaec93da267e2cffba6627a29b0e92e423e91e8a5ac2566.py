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
    K,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # Gather column indices for this row
    idx = tl.load(idx_ptr + row * M + offs, mask=mask, other=0)
    # Load gathered x values: x[row, idx]
    vals = tl.load(x_ptr + row * K + idx, mask=mask, other=0.0)
    # Load param p[idx]
    pvals = tl.load(p_ptr + idx, mask=mask, other=0.0)
    res = vals * pvals
    tl.store(out_ptr + row * M + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        B, K = x.shape
        M = indices.shape[1]
        out = torch.empty((B, M), dtype=x.dtype, device=x.device)
        param_to_use = self.param_dict["param_0"]

        BLOCK_SIZE = triton.next_power_of_2(max(M, 1))
        _gather_mul_kernel[(B,)](
            x, indices, param_to_use, out,
            K, M,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
