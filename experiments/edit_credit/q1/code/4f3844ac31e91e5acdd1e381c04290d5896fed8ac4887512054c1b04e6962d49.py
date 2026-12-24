import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_isin_kernel(x_ptr, elements_ptr, out_ptr, n_elements, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    # ReLU6: clamp to [0, 6]
    x = tl.minimum(tl.maximum(x, 0.0), 6.0)
    # isin: check if x is in elements
    result = tl.zeros([BLOCK], dtype=tl.int32)
    for i in range(n_elements):
        elem = tl.load(elements_ptr + i)
        result += tl.where(x == elem, 1, 0)
    out = (result > 0).to(tl.int32)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, relu6_input_shape, isin_elements):
        super().__init__()
        self.isin_elements = nn.Parameter(
            torch.tensor(isin_elements, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        total = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _relu6_isin_kernel[grid](
            x, self.isin_elements, out,
            self.isin_elements.shape[0], total,
            BLOCK=BLOCK,
        )
        return out
