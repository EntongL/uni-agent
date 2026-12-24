import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, y_ptr, cond_ptr, n_elements,
                       dim0, dim1, dim2, shift0, shift1,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    # scalar condition in the tensor's native dtype (fp16), exactly 0.5
    c = tl.load(cond_ptr)
    for start in tl.range(pid * BLOCK_SIZE, n_elements, npg * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        # decompose the flat index into (d0, d1, d2) for the 3D tensor
        d2 = offs % dim2
        r01 = offs // dim2
        d1 = r01 % dim1
        d0 = r01 // dim1
        # torch.roll(x, shifts=(shift0, shift1), dims=(0, 1)):
        #   out[d0,d1,d2] = in[(d0 - shift0) mod dim0, (d1 - shift1) mod dim1, d2]
        sd0 = (d0 - shift0) % dim0
        sd1 = (d1 - shift1) % dim1
        src = (sd0 * dim1 + sd1) * dim2 + d2
        # replicate the reference exactly: where is done in the native dtype
        # (NPU torch.where keeps fp16 for a 0-d scalar, no fp32 promotion),
        # then the roll is a pure gather of those native-dtype values.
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
        dim2 = x.shape[2]
        n_elements = x.numel()
        # keep the condition a 0-d tensor on device in the tensor's dtype so
        # tl.load yields a native-dtype scalar (exact 0.5), not a list
        cond = self.condition_tensor.to(device=x.device, dtype=x.dtype)

        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (256,)
        _where_roll_kernel[grid](x, y, cond, n_elements,
                                 dim0, dim1, dim2, self.shift[0], self.shift[1],
                                 BLOCK_SIZE=BLOCK_SIZE)
        return y
