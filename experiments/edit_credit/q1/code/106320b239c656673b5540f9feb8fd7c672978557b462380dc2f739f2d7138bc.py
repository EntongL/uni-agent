import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(x_ptr, params_ptr, out_ptr, n_elements,
                     BLOCK_SIZE: tl.constexpr, NUM_PARAMS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    e = tl.exp(-2.0 * x)
    y = (1.0 - e) / (1.0 + e)

    for p in tl.static_range(NUM_PARAMS):
        val = tl.load(params_ptr + p)
        y = y + val

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1)
        n_elements = x2d.numel()

        params = torch.cat([p.reshape(1) for p in self.param_list])
        params = params.to(x2d.dtype)

        out = torch.empty_like(x2d)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_add_kernel[grid](
            x2d, params, out, n_elements,
            BLOCK_SIZE=BLOCK_SIZE, NUM_PARAMS=len(self.param_list),
        )
        return out.reshape(orig_shape)
