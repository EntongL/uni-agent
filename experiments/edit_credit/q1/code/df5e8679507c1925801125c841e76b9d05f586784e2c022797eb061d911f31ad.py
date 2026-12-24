import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_logical_and_flat_kernel(
    X_ptr, E_ptr, OUT_ptr,
    numel, Elen,
    BLOCK_X: tl.constexpr,
):
    pid = tl.program_id(0)
    rx = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    mvalid = rx < numel

    xv = tl.load(X_ptr + rx, mask=mvalid, other=0.0)
    one = xv == 1.0

    # isin: does any element equal xv ? x binary, but keep general exact-eq.
    # Loop elements as scalars to keep intermediates 1D.
    found = tl.zeros((BLOCK_X,), dtype=tl.int1)
    for e in tl.range(0, Elen):
        ev = tl.load(E_ptr + e)
        hit = (xv == ev)
        found = found | hit

    res = found & one
    tl.store(OUT_ptr + rx, res, mask=mvalid)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self._numel = int(torch.tensor(input_shape).prod().item()) if hasattr(torch.tensor(input_shape), "prod") else int(input_shape[0] * input_shape[1])
        self._E = int(elements_shape[0])

    def forward(self, x):
        x = x.contiguous()
        E = self.elements.contiguous()
        numel = x.numel()
        El = self._E
        out = torch.empty_like(x)

        BLOCK_X = 512
        grid = (triton.cdiv(numel, BLOCK_X),)
        _isin_logical_and_flat_kernel[grid](
            x, E, out, numel, El,
            BLOCK_X=BLOCK_X,
        )
        return out
