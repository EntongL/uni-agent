import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu6_isin_kernel(X, Elem, OUT, N, ISIN_N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # ReLU6: clamp to [0, 6]
    r = tl.maximum(tl.minimum(x, 6.0), 0.0)
    # isin: check membership in Elem[0..ISIN_N)
    hit = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for i in tl.static_range(ISIN_N):
        e = tl.load(Elem + i)
        hit = hit | (r == e)
    out = hit.to(tl.int8)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, relu6_input_shape, isin_elements):
        super().__init__()
        self.isin_elements = nn.Parameter(torch.tensor(isin_elements, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu6_isin_kernel[grid](x, self.isin_elements, out, N, self.isin_elements.numel(), BLOCK_SIZE=BLOCK_SIZE)
        return out
