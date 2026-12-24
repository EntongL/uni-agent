import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                        F, BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_F)
    mask = offs < F

    # idx[b, f] in [0, F); the element x[b, idx[b, f]] is the UNIQUE minimum of
    # row b (all other elements are fresh independent normals), so it is the
    # (idx+1)-th smallest of the row and equals argmin_r |x[b, r] - x[b, idx]|.
    idxf = tl.load(idx_ptr + b * F + offs, mask=mask, other=0).to(tl.float32) + 1.0  # (BLOCK_F,)
    xf = tl.load(x_ptr + b * F + offs, mask=mask, other=0.0)                          # (BLOCK_F,)

    # per (r, t): is x[b, r] the (idx[b, t]+1)-th smallest of the row?
    eq = (offs[None, :] + 1).to(tl.float32) == idxf[:, None]   # (BLOCK_F, BLOCK_F)  [r, t]
    gv = tl.sum(tl.where(eq, xf[None, :], 0.0), axis=1)        # (BLOCK_F,) [t] == x[b, idx[b, t]]

    p = tl.load(p_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + b * F + offs, gv * p, mask=mask)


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
        _gather_mul_kernel[(B,)](x, indices, p, out, F,
                                 BLOCK_F=triton.next_power_of_2(F))
        return out
