import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sigmoid_linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, input_size, output_size,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // output_size
    col = pid % output_size

    # Load the row of x and compute inclusive cumsum along dim=1
    in_offs = tl.arange(0, BLOCK_IN)
    in_mask = in_offs < input_size
    x_row = tl.load(x_ptr + row * input_size + in_offs, mask=in_mask, other=0.0)
    x_cum = tl.cumsum(x_row, axis=0)

    # Load weight column (w is [output_size, input_size]) and bias
    w_col = tl.load(w_ptr + col * input_size + in_offs, mask=in_mask, other=0.0)
    b_val = tl.load(b_ptr + col)

    # Linear: dot(x_cum, w_col) + b
    y = tl.sum(x_cum * w_col, axis=0) + b_val

    # Sigmoid
    result = tl.sigmoid(y)

    tl.store(out_ptr + row * output_size + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.fc = torch.nn.Linear(input_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.output_size), dtype=x.dtype, device=x.device)
        batch_size = x.shape[0]
        grid = (batch_size * self.output_size,)
        _cumsum_sigmoid_linear_kernel[grid](
            x, self.fc.weight, self.fc.bias, out,
            batch_size, self.input_size, self.output_size,
            BLOCK_IN=16, BLOCK_OUT=16,
        )
        return out
