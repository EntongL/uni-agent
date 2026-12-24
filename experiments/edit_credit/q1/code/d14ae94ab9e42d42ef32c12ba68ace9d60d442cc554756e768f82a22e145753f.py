import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_floor_kernel(X1, T1, X2, OUT,
                              N_TOTAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_TOTAL

    x1 = tl.load(X1 + offs, mask=mask)
    t1 = tl.load(T1 + offs, mask=mask)
    x2 = tl.load(X2 + offs, mask=mask)

    y1 = (x1 != 0.0) & (t1 != 0.0)
    fx2 = tl.floor(x2)
    y2_bool = fx2 != 0.0

    res = y1 & y2_bool
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape1, shape2):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(*shape1))
        self.tensor2 = torch.nn.Parameter(torch.randn(*shape2))

    def forward(self, x1, x2):
        t1 = self.tensor1
        x1c = x1.contiguous()
        t1c = t1.contiguous()
        x2c = x2.contiguous()
        N_TOTAL = x1.numel()
        out = torch.empty(N_TOTAL, dtype=torch.bool, device=x1.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N_TOTAL, BLOCK_SIZE),)
        _logical_and_floor_kernel[grid](x1c, t1c, x2c, out, N_TOTAL,
                                        BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x1)
