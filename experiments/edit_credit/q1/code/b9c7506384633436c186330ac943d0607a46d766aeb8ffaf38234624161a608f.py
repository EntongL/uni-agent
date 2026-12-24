import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                        F, F_TILES, BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    f = tl.program_id(1)
    offs = f * BLOCK_F + tl.arange(0, BLOCK_F)      # global columns in this chunk
    mask = offs < F

    idx = tl.load(idx_ptr + b * F + offs, mask=mask, other=0).to(tl.int32)
    xg = tl.load(x_ptr + b * F + idx, mask=mask, other=0.0)   # gather x[b, idx[b, f]]
    p = tl.load(p_ptr + offs, mask=mask, other=0.0)           # contiguous param slice
    tl.store(out_ptr + b * F + offs, xg * p, mask=mask)       # contiguous store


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
        p = self.param_dict["param_0"]
        if p.dim() > 1:
            p = p.reshape(-1)
        B, F = x.shape
        out = torch.empty_like(x)
        BLOCK_F = 128
        f_tiles = (F + BLOCK_F - 1) // BLOCK_F
        _gather_mul_kernel[(B, f_tiles)](x, indices, p, out, F, f_tiles,
                                         BLOCK_F=BLOCK_F)
        return out
