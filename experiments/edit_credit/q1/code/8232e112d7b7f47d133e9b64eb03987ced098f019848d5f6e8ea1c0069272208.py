import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       x_stride_b, idx_stride_b, out_stride_b,
                       BLOCK_B: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    bmask = offs_b < BLOCK_B

    idx = tl.load(idx_ptr + offs_b * idx_stride_b, mask=bmask, other=0)
    gathered = tl.load(x_ptr + offs_b * x_stride_b + idx, mask=bmask, other=0.0)
    p = tl.load(p_ptr + offs_c)
    out = gathered[:, None] * p[None, :]
    tl.store(out_ptr + offs_b[:, None] * out_stride_b + offs_c[None, :], out,
             mask=bmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        B, C = x.shape
        out = torch.empty_like(x)
        param_to_use = self.param_dict["param_0"]
        BLOCK_B = 32
        BLOCK_C = 64
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(C, BLOCK_C))
        _gather_mul_kernel[grid](x, indices, param_to_use, out,
                                 x.stride(0), indices.stride(0), out.stride(0),
                                 BLOCK_B=BLOCK_B, BLOCK_C=BLOCK_C)
        return out
