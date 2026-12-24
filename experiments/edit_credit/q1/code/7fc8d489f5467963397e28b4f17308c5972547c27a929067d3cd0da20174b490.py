import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_kernel(x_ptr, p_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xv = tl.load(x_ptr + offs, mask=mask)
    pv = tl.load(p_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, xv * pv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        # torch.gather produces the per-row gathered tensor (each row takes the
        # column selected by indices[:, 0], repeated across the row); param_0
        # broadcasts over the batch. The elementwise multiply is done in Triton.
        gather_result = torch.gather(x, 1, indices)
        param = self.param_dict["param_0"]
        out = torch.empty_like(gather_result)
        numel = gather_result.numel()
        BS = 1024
        grid = (triton.cdiv(numel, BS),)
        _mul_kernel[grid](gather_result, param, out, numel, BLOCK_SIZE=BS)
        return out
