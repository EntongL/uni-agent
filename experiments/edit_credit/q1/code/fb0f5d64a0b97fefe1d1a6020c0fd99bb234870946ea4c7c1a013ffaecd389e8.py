import torch
import triton
import triton.language as tl


@triton.jit
def _linear_cat_add_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                           input_dim, output_dim1, output_dim2,
                           BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    # x: (M, input_dim), out: (M, output_dim1 + output_dim2)
    # out[m, j] = 2 * (x1[m,j] if j<od1 else x2[m, j-od1])
    m = tl.program_id(0)
    j0 = tl.program_id(1) * BLOCK_OUT
    # load x row tile
    in_off = tl.arange(0, BLOCK_IN)
    x_row = tl.load(x_ptr + m * input_dim + in_off, mask=in_off < input_dim, other=0.)
    # determine which linear this block belongs to
    # total out cols = output_dim1 + output_dim2
    total_out = output_dim1 + output_dim2
    # for each output col in this block
    out_off = j0 + tl.arange(0, BLOCK_OUT)
    # compute result for each col
    # if col < output_dim1: use w1, else use w2
    # We handle by computing both and selecting
    # For simplicity, compute dot with appropriate weight
    # Since BLOCK_OUT may span the boundary, handle element-wise
    # Load weight rows: w1 is (output_dim1, input_dim), w2 is (output_dim2, input_dim)
    # For cols in [j0, j0+BLOCK_OUT):
    #   if col < output_dim1: result = dot(x_row, w1[col, :]) + b1[col]
    #   else: result = dot(x_row, w2[col - output_dim1, :]) + b2[col - output_dim1]
    # We'll do this in a loop over BLOCK_OUT elements
    result = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for i in range(0, BLOCK_OUT):
        col = j0 + i
        if col < output_dim1:
            w_row = tl.load(w1_ptr + col * input_dim + in_off, mask=in_off < input_dim, other=0.)
            val = tl.sum(x_row * w_row) + tl.load(b1_ptr + col)
        else:
            col2 = col - output_dim1
            w_row = tl.load(w2_ptr + col2 * input_dim + in_off, mask=in_off < input_dim, other=0.)
            val = tl.sum(x_row * w_row) + tl.load(b2_ptr + col2)
        result = tl.where(tl.arange(0, BLOCK_OUT) == i, val, result)
    tl.store(out_ptr + m * total_out + out_off, result * 2, mask=out_off < total_out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim1, output_dim2, dim):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_dim, output_dim1)
        self.linear2 = torch.nn.Linear(input_dim, output_dim2)
        self.dim = dim
        self.input_dim = input_dim
        self.output_dim1 = output_dim1
        self.output_dim2 = output_dim2

    def forward(self, x):
        out = torch.empty((x.shape[0], self.output_dim1 + self.output_dim2), device=x.device, dtype=x.dtype)
        BLOCK_IN = 32
        BLOCK_OUT = 8
        grid = (x.shape[0], (self.output_dim1 + self.output_dim2) // BLOCK_OUT)
        _linear_cat_add_kernel[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias, out,
            self.input_dim, self.output_dim1, self.output_dim2,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out
