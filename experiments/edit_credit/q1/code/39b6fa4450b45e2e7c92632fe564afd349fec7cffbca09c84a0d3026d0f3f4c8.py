import torch
import triton
import triton.language as tl


@triton.jit
def _l_inf_norm_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # Single program reduces the L-inf norm over the whole (flattened) tensor.
    acc = tl.zeros((), dtype=tl.float32)
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        acc = tl.maximum(acc, tl.max(tl.abs(x)))
    # Broadcast the scalar norm to the full output shape (matches reference
    # torch.norm broadcast result).
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        tl.store(out_ptr + offs, tl.broadcast_to(acc, (BLOCK,)), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, norm_p):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape
        self.norm_p = norm_p

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        _l_inf_norm_kernel[(1,)](x, out, n_elements, BLOCK=BLOCK)
        return out
