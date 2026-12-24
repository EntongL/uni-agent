import torch
import triton
import triton.language as tl


@triton.jit
def _pow_where_isinf_kernel(X, Y, exponent, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # pow with float exponent via exp(e * ln(x)); guard x<=0 domain like torch.pow on floats
    # torch.pow(x, e) for float e: uses powr. Reproduce with libdevice-style pow via **.
    res = x ** exponent
    # where(isinf(res), 0, res)
    inf_val = float("inf")
    is_inf = (res == inf_val) | (res == -inf_val)
    res = tl.where(is_inf, 0.0, res)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent):
        super(ModelNew, self).__init__()
        self.exponent = exponent

    def forward(self, x):
        exponent = self.exponent
        if isinstance(exponent, torch.Tensor):
            exponent_val = float(exponent.item())
        else:
            exponent_val = float(exponent)

        x_orig = x
        y = torch.empty_like(x_orig)

        n_elements = x_orig.numel()
        x_flat = x_orig.contiguous()
        y_flat = y.view(-1)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_where_isinf_kernel[grid](x_flat, y_flat, exponent_val, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return y.view(x_orig.shape)
