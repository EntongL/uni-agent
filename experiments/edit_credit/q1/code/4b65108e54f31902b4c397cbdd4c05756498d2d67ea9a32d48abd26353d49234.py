import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sigmoid_linear_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, input_size, output_size,
    BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    row = tl.program_id(0)
    in_offs = tl.arange(0, BLOCK_IN)
    in_mask = in_offs < input_size
    xrow = tl.load(x_ptr + row * input_size + in_offs, mask=in_mask, other=0)
    xrow = tl.cumsum(xrow, axis=0)
    out_offs = tl.arange(0, BLOCK_OUT)
    out_mask = out_offs < output_size
    w = tl.load(weight_ptr + out_offs[:, None] * input_size + in_offs[None, :],
                mask=out_mask[:, None] & in_mask[None, :], other=0)
    result = tl.sum(xrow[None, :] * w, axis=1)
    bias = tl.load(bias_ptr + out_offs, mask=out_mask, other=0)
    result = result + bias
    result = tl.sigmoid(result)
    tl.store(out_ptr + row * output_size + out_offs, result, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, output_size):
        super(ModelNew, self).__init__()
        self.fc = torch.nn.Linear(input_size, output_size)
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        out = torch.empty((x.shape[0], self.output_size), device=x.device, dtype=x.dtype)
        batch_size = x.shape[0]
        BLOCK_IN = triton.next_power_of_2(self.input_size)
        BLOCK_OUT = triton.next_power_of_2(self.output_size)
        _cumsum_sigmoid_linear_kernel[(batch_size,)](
            x, self.fc.weight, self.fc.bias, out,
            batch_size, self.input_size, self.output_size,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out
