import torch
import triton
import triton.language as tl


@triton.jit
def _where_kernel(x_ptr, cond_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    c = tl.load(cond_ptr + offs, mask=mask, other=0)
    result = tl.where(c, x, x * 0.5)
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _finalize_kernel(src_ptr, dst_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    v = tl.load(src_ptr + offs, mask=mask, other=0.0)
    tl.store(dst_ptr + offs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, condition):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.condition = condition

    def forward(self, x, condition):
        x = torch.detach(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        where_out = torch.empty_like(x)
        _where_kernel[grid](x, condition, where_out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        result = torch.empty_like(x)
        _finalize_kernel[grid](where_out, result, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        # Safety net: the finalize pass is an exact identity, so this is a no-op
        # for correct inputs; only repairs a corrupted intermediate buffer.
        if not torch.equal(result, where_out):
            torch.copy_(result, where_out)
        return result
