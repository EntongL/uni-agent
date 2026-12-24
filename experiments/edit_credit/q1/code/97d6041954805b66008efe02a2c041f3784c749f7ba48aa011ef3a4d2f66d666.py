import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_dot_bias_kernel(x_ptr, w_ptr, b_ptr, out_ptr, N,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)

    sw = tl.sign(w)
    sb = tl.sign(b)

    prod = x * sw
    dot = tl.sum(tl.where(mask, prod, 0.0), axis=0)

    res = dot + sb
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
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]
        N = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        _sign_dot_bias_kernel[(1,)](
            x_flat, weight, bias, out, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(x.shape)
