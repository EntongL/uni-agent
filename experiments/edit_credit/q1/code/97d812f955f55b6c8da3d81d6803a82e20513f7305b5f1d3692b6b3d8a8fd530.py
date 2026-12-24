import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(
    x_ptr, ind_ptr, p_ptr, out_ptr,
    B, C, idx_stride,
    BLOCK_B: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)

    b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    bmask = b < B
    kmask = k < C

    base = b[:, None] * C
    col = tl.load(ind_ptr + b * idx_stride, mask=bmask, other=0)
    col = col.to(tl.int64)

    offs = base + col[:, None] + k[None, :]
    mask = bmask[:, None] & kmask[None, :]

    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    pv = tl.load(p_ptr + k, mask=kmask, other=0.0)
    out = xv * pv[None, :]

    tl.store(out_ptr + offs, out, mask=mask)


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
        B, C = x.shape

        p0 = self.param_dict["param_0"].reshape(1, -1).contiguous()
        out = torch.empty_like(x)

        BLOCK_B = 16
        BLOCK_K = 64
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(C, BLOCK_K))
        _gather_mul_kernel[grid](
            x, indices, p0, out,
            B, C, indices.stride(0),
            BLOCK_B=BLOCK_B, BLOCK_K=BLOCK_K,
        )
        return out
