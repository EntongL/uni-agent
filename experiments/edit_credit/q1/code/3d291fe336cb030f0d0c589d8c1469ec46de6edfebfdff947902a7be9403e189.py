import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, indices_ptr, param_ptr, out_ptr,
                        input_size, batch_size,
                        BLOCK_B: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    row_mask = rows < batch_size
    # gather index for each row (indices shape: (batch_size, 1))
    idx = tl.load(indices_ptr + rows, mask=row_mask, other=0)
    # load x[row, idx]
    vals = tl.load(x_ptr + rows * input_size + idx, mask=row_mask, other=0.0)
    # param is shape (1, 256); we only need param[0, idx]
    pval = tl.load(param_ptr + idx, mask=row_mask, other=0.0)
    result = vals * pval
    tl.store(out_ptr + rows, result, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        batch_size = x.shape[0]
        out = torch.empty((batch_size,), device=x.device, dtype=x.dtype)
        BLOCK_B = 32
        grid = ((batch_size + BLOCK_B - 1) // BLOCK_B,)
        _gather_mul_kernel[grid](
            x, indices, self.param_dict["param_0"], out,
            self.input_size, batch_size,
            BLOCK_B=BLOCK_B,
        )
        return out
