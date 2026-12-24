import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool1d_kernel(
    x_ptr, out_ptr,
    N, C, in_len, out_len,
    BLOCK_C: tl.constexpr,
):
    # x is (N, C, in_len), out is (N, C, out_len)
    # pool along last dim: out[n, c, i] = mean(x[n, c, i*ratio : (i+1)*ratio])
    n = tl.program_id(0)
    c_start = tl.program_id(1) * BLOCK_C
    ratio = in_len // out_len
    for i in range(out_len):
        start = i * ratio
        total = tl.zeros([BLOCK_C], dtype=x_ptr.dtype.element_ty)
        for k in range(ratio):
            total += tl.load(x_ptr + (n * C + c_start + tl.arange(0, BLOCK_C)) * in_len + start + k)
        out_val = total / ratio
        tl.store(out_ptr + (n * C + c_start + tl.arange(0, BLOCK_C)) * out_len + i, out_val)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, in_len = x.shape
        out = torch.empty((N, C, self.output_size), dtype=x.dtype, device=x.device)
        BLOCK_C = 128
        grid = (N, (C + BLOCK_C - 1) // BLOCK_C)
        _adaptive_avgpool1d_kernel[grid](x, out, N, C, in_len, self.output_size, BLOCK_C=BLOCK_C)
        return out
