import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(x_ptr, idx_ptr, out_ptr, N, C):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    if pid_c < C:
        col = tl.load(idx_ptr + pid_m * C + pid_c)
        val = tl.load(x_ptr + pid_m * N + col)
        val = tl.floor(val + 0.5)
        tl.store(out_ptr + pid_m * C + pid_c, val)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.num_classes = num_classes

    def forward(self, x, index):
        x = x.contiguous()
        index = index.contiguous()
        M, N = x.shape
        C = index.shape[1]
        out = torch.empty((M, C), device=x.device, dtype=x.dtype)
        grid = (M, C)
        _round_gather_kernel[grid](x, index, out, N, C)
        return out
