import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool1d_kernel(
    x_ptr, out_ptr,
    in_len, out_len, C,
    BLOCK_C: tl.constexpr,
):
    n = tl.program_id(0)
    ratio = in_len // out_len
    for i in range(out_len):
        start = i * ratio
        total = tl.zeros([BLOCK_C], dtype=x_ptr.dtype.element_ty)
        for k in range(ratio):
            total += tl.load(x_ptr + (n * in_len + start + k) * C + tl.arange(0, BLOCK_C))
        out_val = total / ratio
        tl.store(out_ptr + (n * out_len + i) * C + tl.arange(0, BLOCK_C), out_val)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, in_len, C = x.shape
        out = torch.empty((N, self.output_size, C), dtype=x.dtype, device=x.device)
        grid = (N,)
        _adaptive_avgpool1d_kernel[grid](x, out, in_len, self.output_size, C, BLOCK_C=64)
        return out
