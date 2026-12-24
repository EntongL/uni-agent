import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_ceil_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Mirror the reference order exactly: first neg, then ceil.
    # Emitting the negation and the ceil as separate tl ops lets the
    # backend's own ceil semantics apply to the negated values, matching
    # torch.ceil(torch.neg(x)) element-wise.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    neg = -x
    v = tl.ceil(neg)
    tl.store(Y + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _neg_ceil_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    x = torch.tensor([0.5, -1.5, 2.3], dtype=torch.float)
    return [x]


def get_init_inputs():
    return []
