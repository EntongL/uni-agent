import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_dot_bias_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Load x and sign(weight), compute partial dot over a tile
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    wv = tl.load(weight_ptr + offs, mask=mask, other=0.0)
    ws = tl.where(wv > 0, 1.0, tl.where(wv < 0, -1.0, 0.0))
    prod = xv * ws

    # Reduce the tile contribution to a scalar dot value
    # tl.sum over the masked tile gives the full dot (grid of 1 program)
    partial = tl.sum(prod, axis=0)

    # Load sign(bias) for output position
    bv = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    bs = tl.where(bv > 0, 1.0, tl.where(bv < 0, -1.0, 0.0))

    res = partial + bs
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size
        self.param_dict = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(input_size, requires_grad=True)),
                "bias": nn.Parameter(torch.randn(input_size, requires_grad=True)),
            }
        )

    def forward(self, x):
        N = self.input_size
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]

        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _sign_dot_bias_kernel[(1,)](
            x, weight, bias, out, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out


def get_inputs():
    return [torch.randn(128)]


def get_init_inputs():
    return [128]
