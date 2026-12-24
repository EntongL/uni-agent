import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_equal_kernel(COND, IN1, IN2, X, RED, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    c = tl.load(COND + offs, mask=mask)
    a = tl.load(IN1 + offs, mask=mask)
    b = tl.load(IN2 + offs, mask=mask)
    sel = tl.where(c > 0, a, b)
    tl.store(X + offs, sel, mask=mask)
    # partial equality reduction: 1 if all a==b in this block (over valid lanes)
    eq = (a == b)
    # for masked-out lanes treat as equal (1) so they don't affect AND
    eq = tl.where(mask, eq, 1)
    prod = tl.min(eq.to(tl.int32))  # AND via min of 0/1
    tl.atomic_min(RED, prod)


class ModelNew(nn.Module):
    def __init__(self, condition_shape, input_shape):
        super().__init__()
        self._cond_shape = condition_shape
        self._in_shape = input_shape

    def forward(self, condition, input1, input2):
        cond = condition.contiguous()
        a = input1.contiguous()
        b = input2.contiguous()
        shape = a.shape
        N = a.numel()
        x = torch.empty_like(a)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        # RED: int32 scalar buffer initialized to 1 (identity for AND-min)
        red = torch.ones(1, dtype=torch.int32, device=a.device)
        _where_equal_kernel[grid](cond, a, b, x, red, N, BLOCK_SIZE=BLOCK_SIZE)
        y = bool(red.item() == 1)
        return x, y


def get_inputs():
    condition_shape = (32, 128)
    input_shape = (32, 128)
    condition = torch.randn(condition_shape)
    input1 = torch.randn(input_shape)
    input2 = torch.randn(input_shape)
    return [condition, input1, input2]


def get_init_inputs():
    return [(32, 128), (32, 256)]
