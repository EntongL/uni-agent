import torch
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(x_ptr, out_ptr, total):
    pid = tl.program_id(0)
    val = tl.load(x_ptr + pid)
    tl.store(out_ptr + pid, val)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.zeros_like(x)
        grid = (total,)
        _copy_kernel[grid](x, out, total, num_warps=1)
        return out
