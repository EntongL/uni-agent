import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       S,
                       BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs_k < S
    col = tl.load(idx_ptr + row * S + offs_k, mask=mask, other=0)
    xv = tl.load(x_ptr + row * S + col, mask=mask, other=0.0)
    pv = tl.load(p_ptr + col, mask=mask, other=0.0)
    tl.store(out_ptr + row * S + offs_k, xv * pv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        B, S = x.shape
        out = torch.empty_like(x)
        BLOCK_K = 1
        while BLOCK_K < S:
            BLOCK_K *= 2
        grid = (B, triton.cdiv(S, BLOCK_K))
        _gather_mul_kernel[grid](x, indices, self.param_dict["param_0"], out,
                                 S, BLOCK_K=BLOCK_K)
        return out
