import torch
import triton
import triton.language as tl


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        # x, y: (batch_size, input_dim)
        # unsqueeze at dim, multiply, scale
        # dim=1: x -> (batch_size, 1, input_dim), y -> (batch_size, 1, input_dim)
        # result: (batch_size, 1, input_dim)
        out_shape = list(x.shape)
        out_shape.insert(dim, 1)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _unsq_mul_kernel[grid](x, y, out, scaling_factor, BLOCK_SIZE)
        return out


@triton.jit
def _unsq_mul_kernel(X, Y, OUT, SCALING, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    mask = offset < X.numel()
    vals = tl.load(X + offset, mask=mask)
    yvals = tl.load(Y + offset, mask=mask)
    result = vals * yvals * SCALING
    tl.store(OUT + offset, result, mask=mask)
