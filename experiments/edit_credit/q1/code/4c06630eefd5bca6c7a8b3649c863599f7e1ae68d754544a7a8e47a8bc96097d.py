import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x, indices, param, out, batch_size, input_size,
                        BLOCK_B: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles a tile of batch rows
    rows = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = rows < batch_size
    # indices shape: (batch_size, 1) -> gather along dim 1
    idx = tl.load(indices + rows, mask=mask, other=0)  # (BLOCK_B,)
    # x shape: (batch_size, input_size); gather x[row, idx[row]]
    vals = tl.load(x + rows * input_size + idx, mask=mask, other=0.0)
    # param shape: (1, 256) -> but we only need scalar-like per-element?
    # Actually param_to_use is (1, 256), and gather_result is (batch_size, 1)
    # result = gather_result * param_to_use  -> broadcasting (batch_size,1) * (1,256) = (batch_size, 256)
    # So we need to store the full result
    # Let's handle this differently - each program handles one row
    pass


@triton.jit
def _gather_mul_kernel_v2(x, indices, param, out, batch_size, input_size,
                          BLOCK_I: tl.constexpr):
    pid = tl.program_id(0)
    # pid corresponds to a row in batch
    row = pid
    idx = tl.load(indices + row)  # scalar
    val = tl.load(x + row * input_size + idx)  # scalar
    # param is (1, 256), result[row, :] = val * param[0, :]
    cols = tl.arange(0, BLOCK_I)
    mask = cols < input_size
    p = tl.load(param + cols, mask=mask, other=0.0)
    tl.store(out + row * input_size + cols, val * p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        batch_size = x.shape[0]
        input_size = x.shape[1]
        out = torch.empty((batch_size, input_size), dtype=x.dtype, device=x.device)
        _gather_mul_kernel_v2[(batch_size,)](
            x, indices, self.param_dict["param_0"], out,
            batch_size, input_size,
            BLOCK_I=256,
        )
        return out
