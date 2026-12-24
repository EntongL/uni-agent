import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(x_ptr, out_ptr, batch, channels, rows, cols, total):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for idx in range(pid, total, num_progs):
        col = idx % cols
        tmp = idx // cols
        row = tmp % rows
        batch_idx = tmp // rows
        max_val = -float('inf')
        for c in range(channels):
            offset = ((batch_idx * channels + c) * rows + row) * cols + col
            val = tl.load(x_ptr + offset)
            val = tl.maximum(val, 0.0)  # relu
            # gelu (tanh approximation)
            inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
            gelu_val = 0.5 * val * (1.0 + tl.math.tanh(inner))
            max_val = tl.maximum(max_val, gelu_val)
        out_offset = (batch_idx * rows + row) * cols + col
        tl.store(out_ptr + out_offset, max_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch, channels, rows, cols = x.shape
        out = torch.empty((batch, 1, rows, cols), device=x.device, dtype=torch.float32)
        total = batch * rows * cols
        grid = (256,)
        _relu_gelu_max_kernel[grid](x, out, batch, channels, rows, cols, total)
        return out
