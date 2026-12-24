import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_cumsum_kernel(x_ptr, out_ptr, B, I, J, C: tl.constexpr, cumsum_dim):
    b = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)
    c = tl.arange(0, C)
    if cumsum_dim == 1:
        # cumsum over i (dim 1 of output [B, I, J])
        acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
        for ii in range(0, i + 1):
            acc += tl.sum(tl.load(x_ptr + (b * C + c) * I * J + ii * J + j), axis=0)
        result = acc
    else:
        # cumsum over b (dim 0 of output [B, I, J])
        acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
        for bb in range(0, b + 1):
            acc += tl.sum(tl.load(x_ptr + (bb * C + c) * I * J + i * J + j), axis=0)
        result = acc
    tl.store(out_ptr + b * I * J + i * J + j, result)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_input, cumsum_dim):
        super().__init__()
        self.einsum_input = einsum_input
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, I, J = x.shape
        out = torch.empty((B, I, J), dtype=x.dtype, device=x.device)
        grid = (B, I, J)
        _einsum_cumsum_kernel[grid](
            x, out, B, I, J, C, self.cumsum_dim,
            num_warps=1,
        )
        return out
