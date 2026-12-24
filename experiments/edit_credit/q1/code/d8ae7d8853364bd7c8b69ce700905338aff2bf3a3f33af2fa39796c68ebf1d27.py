import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_min_kernel(a_ptr, b_ptr, out_ptr, min_value, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        a = tl.load(a_ptr + idx, mask=mask)
        b = tl.load(b_ptr + idx, mask=mask)
        x = a - b
        x = tl.maximum(x, min_value)
        tl.store(out_ptr + idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, min_value):
        super().__init__()
        self.min_value = min_value

    def forward(self, x_tensor_1, x_tensor_2):
        x = torch.empty_like(x_tensor_1)
        n_elements = x_tensor_1.numel()
        BLOCK = 1024
        grid = (256,)
        _sub_clamp_min_kernel[grid](
            x_tensor_1,
            x_tensor_2,
            x,
            self.min_value,
            n_elements,
            BLOCK=BLOCK,
        )
        return x
