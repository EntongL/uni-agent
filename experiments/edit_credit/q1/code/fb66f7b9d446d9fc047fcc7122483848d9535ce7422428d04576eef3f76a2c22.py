import torch
import triton
import triton.language as tl


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        # x, y: (batch_size, input_dim)
        # unsqueeze at dim, multiply, scale
        out_shape = list(x.shape)
        out_shape.insert(dim, 1)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mul_kernel[grid](x, y, out, n_elements, BLOCK_SIZE)
        out = out * scaling_factor
        return out


@triton.jit
def _mul_kernel(X, Y, OUT, N_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    mask = offset < N_ELEMENTS
    vals = tl.load(X + offset, mask=mask)
    yvals = tl.load(Y + offset, mask=mask)
    result = vals * yvals
    tl.store(OUT + offset, result, mask=mask)
