import torch
import triton
import triton.language as tl


@triton.jit
def _nonzero_multiply_zeros_like_kernel(x_ptr, out_ptr, n_elements,
                                        multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask)
    # Faithful semantics: keep multiplied value where element is nonzero,
    # else 0 (matches zeros_like + scatter of multiplied[nonzero]).
    res = tl.where(xv != 0, xv * multiplier, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.view(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        if n_elements == 0:
            return out.view_as(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _nonzero_multiply_zeros_like_kernel[grid](
            x_flat, out, n_elements, self.multiplier, BLOCK_SIZE=BLOCK_SIZE
        )
        return out.view(orig_shape)
