import torch
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_add_kernel(
    x_ptr, w_ptr, lin_bias_ptr, add_bias_ptr, out_ptr,
    out_features,
    BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    row = tl.program_id(0)

    # load x row: [BLOCK_IN]
    x_val = tl.load(x_ptr + row * BLOCK_IN + tl.arange(0, BLOCK_IN))

    # loop over output tiles
    for out_off in range(0, out_features, BLOCK_OUT):
        cols = out_off + tl.arange(0, BLOCK_OUT)
        w_block = tl.load(w_ptr + cols[:, None] * BLOCK_IN + tl.arange(0, BLOCK_IN)[None, :])

        # matmul: [BLOCK_OUT]
        result = tl.sum(x_val[None, :] * w_block, axis=1)

        # add linear bias
        lin_bias = tl.load(lin_bias_ptr + cols)
        result = result + lin_bias

        # GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        c1 = 0.7978845608028654
        c2 = 0.044715
        inner = c1 * (result + c2 * result * result * result)
        exp_neg_2x = tl.exp(-2.0 * inner)
        tanh_val = (1.0 - exp_neg_2x) / (1.0 + exp_neg_2x)
        gelu_val = 0.5 * result * (1.0 + tanh_val)

        # add residual bias
        add_bias = tl.load(add_bias_ptr + cols)
        out_val = gelu_val + add_bias

        tl.store(out_ptr + row * out_features + cols, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        self.gelu = torch.nn.GELU()
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(x.shape[0], self.linear.out_features, dtype=x.dtype, device=x.device)
        grid = (x.shape[0],)
        _linear_gelu_add_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            self.linear.out_features,
            BLOCK_IN=self.linear.in_features,
            BLOCK_OUT=64,
        )
        return out
