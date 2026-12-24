import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        result = x >= threshold
        tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _normalize_kernel(y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # F.normalize default: p=2, dim=None -> normalize over all elements
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        total += y * y
    norm = tl.sqrt(tl.sum(total))
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs, y / norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, threshold):
        super().__init__()
        self.threshold = threshold
        self.input_shape = input_shape

    def forward(self, x, y):
        x_out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        y_out = torch.empty_like(y)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _ge_kernel[grid](x, x_out, self.threshold, n_elements, BLOCK=BLOCK)
        _normalize_kernel[grid](y, y_out, n_elements, BLOCK=BLOCK)
        return x_out, y_out
