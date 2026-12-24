import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(x, weight, result,
                    batch_size, input_size,
                    BLOCK_SIZE: tl.constexpr):
    batch = tl.program_id(0)
    row = tl.program_id(1)

    # pointer to x[batch, row, :]
    x_row_base = x + (batch * input_size + row) * input_size
    # accumulate sum_k x[b, row, k] * weight[b, k, col]
    # We loop over cols in blocks
    col_start = tl.program_id(2) * BLOCK_SIZE
    offs_col = col_start + tl.arange(0, BLOCK_SIZE)
    mask_col = offs_col < input_size

    acc = tl.zeros((BLOCK_SIZE,), dtype=x.dtype.element_ty)
    for k in range(input_size):
        x_ik = tl.load(x_row_base + k)
        w_k_col = tl.load(weight + (batch * input_size + k) * input_size + offs_col,
                          mask=mask_col, other=0.0)
        acc += x_ik * w_k_col

    # divide by x[b, row, col]
    x_row_col = tl.load(x_row_base + offs_col, mask=mask_col, other=1.0)
    out = acc / x_row_col
    tl.store(result + (batch * input_size + row) * input_size + offs_col, out, mask=mask_col)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, batch_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.batch_size = batch_size
        self.weight = torch.nn.Parameter(torch.Tensor(batch_size, input_size, input_size))
        torch.nn.init.uniform_(self.weight, -0.1, 0.1)

    def forward(self, x):
        result = torch.empty_like(x)
        batch_size = self.batch_size
        input_size = self.input_size
        BLOCK_SIZE = 16
        grid = (batch_size, input_size, triton.cdiv(input_size, BLOCK_SIZE))
        _bmm_div_kernel[grid](x, self.weight, result, batch_size, input_size,
                              BLOCK_SIZE=BLOCK_SIZE)
        return result
