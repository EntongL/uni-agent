import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_floor_kernel(
    X1,          # *fp : forward input x1
    T1,          # *fp : self.tensor1 parameter
    X2,          # *fp : forward input x2
    OUT,         # *i1 : output bool tensor
    numel,       # i32
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x1 = tl.load(X1 + offs, mask=mask, other=0.0)
    t1 = tl.load(T1 + offs, mask=mask, other=0.0)
    x2 = tl.load(X2 + offs, mask=mask, other=0.0)

    fx = tl.floor(x2)
    res = (x1 != 0.0) & (t1 != 0.0) & (fx != 0.0)
    tl.store(OUT + offs, res, mask=mask)


def _flat_numel(shape):
    n = 1
    for s in shape:
        n *= int(s)
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        # Mirror reference: tensor1 used in forward, tensor2 created but unused.
        self.tensor1 = torch.nn.Parameter(torch.randn(*shape1))
        self.tensor2 = torch.nn.Parameter(torch.randn(*shape2))

    def forward(self, x1, x2):
        numel = _flat_numel(x1.shape)
        out_shape = x1.shape
        if numel == 0:
            return torch.empty(out_shape, dtype=torch.bool, device=x1.device)

        out = torch.empty(out_shape, dtype=torch.bool, device=x1.device)
        numel_i = int(numel)

        x1c = x1.contiguous().view(-1)
        t1c = self.tensor1.contiguous().view(-1)
        x2c = x2.contiguous().view(-1)
        outc = out.view(-1)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel_i, BLOCK_SIZE),)
        _logical_and_floor_kernel[grid](
            x1c, t1c, x2c, outc,
            numel_i,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
