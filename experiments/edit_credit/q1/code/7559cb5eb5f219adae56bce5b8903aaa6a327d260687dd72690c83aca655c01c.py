import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(inp, out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    v = tl.load(inp + offs, mask=mask)
    tl.store(out + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        B, C, H, W = input_tensor.shape
        k = self.kernel_size
        s = self.stride
        pad = self.padding
        H_out = (H + 2 * pad - k) // s + 1
        W_out = (W + 2 * pad - k) // s + 1
        out = torch.empty((B, H_out * W_out, C * k * k),
                          device=input_tensor.device, dtype=input_tensor.dtype)
        numel = out.numel()
        BLOCK = 1024
        _copy_kernel[(triton.cdiv(numel, BLOCK),)](input_tensor, out, numel, BLOCK=BLOCK)
        return out
