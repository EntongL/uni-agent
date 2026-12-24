import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_and_equal_kernel(
    cond_ptr, i1_ptr, i2_ptr, x_ptr, flag_ptr,
    n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cond = tl.load(cond_ptr + offs, mask=mask)
    a = tl.load(i1_ptr + offs, mask=mask)
    b = tl.load(i2_ptr + offs, mask=mask)

    res = tl.where(cond > 0, a, b)
    tl.store(x_ptr + offs, res, mask=mask)

    # elementwise inequality contribution; any mismatch => not equal
    diff = tl.where(mask, (a != b).to(tl.int32), 0)
    tl.atomic_add(flag_ptr, tl.sum(diff, 0))


class ModelNew(nn.Module):
    def __init__(self, condition_shape, input_shape):
        super().__init__()

    def forward(self, condition, input1, input2):
        cond = condition.contiguous()
        i1 = input1.contiguous()
        i2 = input2.contiguous()

        x = torch.empty_like(i1)

        n_elem = i1.numel()
        flag = torch.zeros(1, dtype=torch.int32, device=i1.device)

        BLOCK_SIZE = 1024
        total_blocks = triton.cdiv(n_elem, BLOCK_SIZE)
        _where_and_equal_kernel[(total_blocks,)](
            cond, i1, i2, x, flag,
            n_elem, BLOCK_SIZE=BLOCK_SIZE,
        )

        y_bool = bool(flag.item() == 0)

        return x, y_bool


batch_size = 32
condition_shape = (batch_size, 128)
input_shape = (batch_size, 128)


def get_inputs():
    condition = torch.randn(condition_shape)
    input1 = torch.randn(input_shape)
    input2 = torch.randn(input_shape)
    return [condition, input1, input2]


def get_init_inputs():
    return [condition_shape, input_shape]
