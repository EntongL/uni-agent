import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _t_sign(v):
    return tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0))


@triton.jit
def _sign_dot_kernel(x_ptr, w_ptr, bias_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # single program computes scalar dot = sum_j x[j]*sign(w[j])
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    sw = _t_sign(w)
    dot = tl.sum(x * sw)
    # broadcast dot to every output lane: out[i] = dot + sign(bias[i])
    boffs = tl.arange(0, BLOCK_SIZE)
    bmask = boffs < N
    b = tl.load(bias_ptr + boffs, mask=bmask, other=0.0)
    sb = _t_sign(b)
    res = dot + sb
    tl.store(out_ptr + boffs, res, mask=bmask)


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

        BLOCK_SIZE = triton.next_power_of_2(max(N, 2))

        _sign_dot_kernel[(1,)](x, weight, bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(128)]


def get_init_inputs():
    return [128]
