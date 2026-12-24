import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(x, y, out, N, scaling_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = N
    start = pid * BLOCK
    if start < total:
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        xv = tl.load(x + offs, mask=mask)
        yv = tl.load(y + offs, mask=mask)
        tl.store(out + offs, xv * yv * scaling_factor, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        shape = x.shape
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        n = x_flat.numel()
        out_shape = list(shape)
        out_shape.insert(dim, 1)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        out_flat = out.reshape(-1)
        # dim=1 means the unsqueeze dim is 1; since both inputs are 2D (batch, input_dim)
        # the flattened multiply is just elementwise over the flat tensors
        # but we need to handle the reshape correctly.
        # x is (batch, input_dim), unsqueeze at dim=1 -> (batch, 1, input_dim)
        # y is (batch, input_dim), unsqueeze at dim=1 -> (batch, 1, input_dim)
        # multiply -> (batch, 1, input_dim)
        # So out[b, 0, c] = x[b, c] * y[b, c] * scaling_factor
        # Flat: out_flat[b * input_dim + c] = x_flat[b * input_dim + c] * y_flat[b * input_dim + c] * scaling_factor
        # This is just elementwise on the flat arrays since the unsqueeze dim is 1.
        BLOCK = 4096
        _kernel[(n // BLOCK,)](x_flat, y_flat, out_flat, n, scaling_factor, BLOCK=BLOCK)
        return out
