import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, y_ptr, cond_ptr, n_elements,
                       dim0, dim1, shift0, shift1,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    c32 = tl.load(cond_ptr).to(tl.float32)
    for start in tl.range(pid * BLOCK_SIZE, n_elements, npg * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        # torch.roll(x, shifts=(shift0, shift1), dims=(0, 1)):
        #   out[idx] = in[(idx - shift0*dim1) mod dim0, (idx - shift1) mod dim1, ...]
        src = offs - shift0 * dim1
        src = (src % dim0) * dim1 + ((src - shift1) % dim1)
        xv = tl.load(x_ptr + src, mask=mask).to(tl.float32)
        # torch.where(x > scalar_cond, x, scalar_cond): the scalar promotes,
        # so torch evaluates the whole where in fp32 and rounds once.
        y32 = tl.where(xv > c32, xv, c32)
        tl.store(y_ptr + offs, y32.to(y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        dim0 = x.shape[0]
        dim1 = x.shape[1]
        n_elements = x.numel()
        # condition as an fp32 scalar (exact 0.5) on the device
        cond = self.condition_tensor.to(device=x.device, dtype=torch.float32)

        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (256,)
        _where_roll_kernel[grid](x, y, cond, n_elements,
                                 dim0, dim1, self.shift[0], self.shift[1],
                                 BLOCK_SIZE=BLOCK_SIZE)
        return y
