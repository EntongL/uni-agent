import torch
import triton
import triton.language as tl


@triton.jit
def _pow_kernel(X, Y, O, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = pid * BLOCK_SIZE
    for _ in range(0, tl.cdiv(n_elements, BLOCK_SIZE * num_progs)):
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        y = tl.load(Y + offs, mask=mask)
        out = x * x + y * y
        tl.store(O + offs, out, mask=mask)
        offs += BLOCK_SIZE * num_progs


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (256,)
        _pow_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out, out
