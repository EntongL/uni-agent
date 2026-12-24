import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_matmul_bias_kernel(x_ptr, w_ptr, bias_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Fused single-launch kernel.
    # out[i] = (sum_j x[j] * sign(w[j])) + sign(bias[i])
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    sw = tl.where(w > 0, 1.0, tl.where(w < 0, -1.0, 0.0))
    dot = tl.sum(x * sw)

    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    sb = tl.where(b > 0, 1.0, tl.where(b < 0, -1.0, 0.0))
    res = dot + sb
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(input_size, requires_grad=True)),
                "bias": nn.Parameter(torch.randn(input_size, requires_grad=True)),
            }
        )
        self.input_size = input_size

    def forward(self, x):
        N = self.input_size
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]
        x = x.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()

        out = torch.empty_like(bias)
        BLOCK_SIZE = triton.next_power_of_2(N)

        _sign_matmul_bias_kernel[(1,)](x, weight, bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(128)]


def get_init_inputs():
    return [128]
