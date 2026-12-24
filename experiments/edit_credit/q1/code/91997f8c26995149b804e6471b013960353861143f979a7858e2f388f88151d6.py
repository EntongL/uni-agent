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
    # scalar condition in the tensor's native dtype (exact on CPU)
    c = tl.load(cond_ptr)
    for start in tl.range(pid * BLOCK_SIZE, n_elements, npg * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        # torch.roll(x, shifts=(shift0, shift1), dims=(0, 1)):
        #   out[idx] = in[(idx - shift0*dim1) mod dim0, (idx - shift1) mod dim1, ...]
        src = offs - shift0 * dim1
        src = (src % dim0) * dim1 + ((src - shift1) % dim1)
        xv = tl.load(x_ptr + src, mask=mask)
        yv = tl.where(xv > c, xv, c)
        tl.store(y_ptr + offs, yv, mask=mask)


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
        # condition in x's dtype, computed on CPU (exact for fp16/bf16/fp32)
        cond = self.condition_tensor.to(device=x.device, dtype=x.dtype)

        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (256,)
        _where_roll_kernel[grid](x, y, cond, n_elements,
                                 dim0, dim1, self.shift[0], self.shift[1],
                                 BLOCK_SIZE=BLOCK_SIZE)
        return y
