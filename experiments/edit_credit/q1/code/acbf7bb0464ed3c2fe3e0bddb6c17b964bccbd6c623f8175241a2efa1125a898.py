import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_matmul_dot_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xb = tl.load(x_ptr + offs, mask=mask, other=0.0)
    wb = tl.load(w_ptr + offs, mask=mask, other=0.0)
    sw = tl.where(wb > 0, 1.0, tl.where(wb < 0, -1.0, 0.0))
    prod = tl.where(mask, xb * sw, 0.0)
    s = tl.sum(prod, axis=0)

    sb = tl.load(b_ptr + offs, mask=mask, other=0.0)
    sv = tl.where(sb > 0, 1.0, tl.where(sb < 0, -1.0, 0.0))
    res = sv + s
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
        self._n = input_size

    def forward(self, x):
        n = self._n
        x = x.reshape(-1)
        out = torch.empty_like(x)
        block = triton.next_power_of_2(max(16, n))
        _sign_matmul_dot_kernel[(1,)](
            x, self.param_dict["weight"], self.param_dict["bias"], out,
            n, BLOCK_SIZE=block,
        )
        return out


def get_inputs():
    return [torch.randn(128)]


def get_init_inputs():
    return [128]
