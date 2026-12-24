import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_min_kernel(x1_ptr, x2_ptr, out_ptr, n_elements, min_value,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        a = tl.load(x1_ptr + idx, mask=mask)
        b = tl.load(x2_ptr + idx, mask=mask)
        result = a - b
        result = tl.maximum(result, min_value)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, min_value):
        super().__init__()
        self.min_value = min_value

    def forward(self, x_tensor_1, x_tensor_2):
        out = torch.empty_like(x_tensor_1)
        n_elements = x_tensor_1.numel()
        grid = (256,)
        _sub_clamp_min_kernel[grid](
            x_tensor_1, x_tensor_2, out, n_elements,
            self.min_value,
            BLOCK=1024,
        )
        return out
