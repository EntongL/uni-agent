import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu6_isin_kernel(x_ptr, elems_ptr, out_ptr, n_elem, isin_n,
                       BLOCK_SIZE: tl.constexpr, ISIN_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # ReLU6: clamp to [0, 6]
    x = tl.minimum(tl.maximum(x, 0.0), 6.0)

    # isin(x, elems): True iff x equals any element (strict, no tolerance)
    k = tl.arange(0, ISIN_N)
    ek = tl.load(elems_ptr + k)
    eq = (x[:, None] == ek[None, :])          # [BLOCK, ISIN_N]
    anymatch = tl.where(tl.sum(eq, 1) > 0, 1, 0)

    tl.store(out_ptr + offs, anymatch, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, relu6_input_shape, isin_elements):
        super().__init__()
        self.relu6 = nn.ReLU6()
        self.isin_elements = nn.Parameter(
            torch.tensor(isin_elements, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.bool)
        n_elem = x.numel()
        x_c = x.contiguous()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _relu6_isin_kernel[grid](
            x_c, self.isin_elements, out, n_elem, self.isin_elements.numel(),
            BLOCK_SIZE=BLOCK_SIZE, ISIN_N=self.isin_elements.numel()
        )
        return out
