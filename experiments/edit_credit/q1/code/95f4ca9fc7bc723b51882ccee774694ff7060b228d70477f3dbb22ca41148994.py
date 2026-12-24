import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(x_ptr, y_ptr, out1_ptr, out2_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    out1 = tl.minimum(x, y)
    ai = (x > 0.5).to(tl.int32)
    bi = (y > 0.5).to(tl.int32)
    s = ai + bi
    out2 = s > 0
    tl.store(out1_ptr + offs, out1, mask=mask)
    tl.store(out2_ptr + offs, out2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        input1 = input1.contiguous()
        input2 = input2.contiguous()
        shape = input1.shape
        dtype = input1.dtype
        device = input1.device

        n_elements = input1.numel()
        out1 = torch.empty(shape, dtype=dtype, device=device)
        out2 = torch.empty(shape, dtype=torch.bool, device=device)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_or_kernel[grid](input1, input2, out1, out2, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
