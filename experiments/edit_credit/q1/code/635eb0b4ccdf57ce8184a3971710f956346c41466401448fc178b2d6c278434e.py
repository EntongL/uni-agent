import torch
import triton
import triton.language as tl


@triton.jit
def _add_div_kernel(X, Out, add_value, div_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x = x + add_value
    x = x / div_value
    tl.store(Out + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, add_value, div_value):
        super(ModelNew, self).__init__()
        self.add_value = add_value
        self.div_value = div_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_ptr = x.reshape(-1)
        out_ptr = out.reshape(-1)
        BLOCK_SIZE = 1024
        total_programs = triton.cdiv(n_elements, BLOCK_SIZE)
        _add_div_kernel[(total_programs,)](
            x_ptr, out_ptr, self.add_value, self.div_value, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [10.0, 2.0]
