import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_isin_kernel(X, ISIN, OUT, N, K: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # ReLU6: clamp(x, 0, 6)
    xc = tl.minimum(tl.maximum(x, 0.0), 6.0)
    # isin: elementwise membership test against K isin values
    match = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    for i in tl.static_range(K):
        v = tl.load(ISIN + i)
        match = match | (xc == v)
    tl.store(OUT + offs, match, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, relu6_input_shape, isin_elements):
        super().__init__()
        self.isin_elements = nn.Parameter(
            torch.tensor(isin_elements, dtype=torch.float32), requires_grad=False
        )
        self.num_isin = len(isin_elements)

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        isin = self.isin_elements.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu6_isin_kernel[grid](x, isin, out, N, self.num_isin, BLOCK_SIZE=BLOCK_SIZE)
        return out
