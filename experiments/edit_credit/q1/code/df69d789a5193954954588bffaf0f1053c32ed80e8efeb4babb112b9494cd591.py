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
    # AdaptiveAvgPool1d: out[n,c,i] = mean(x[n,c, start:end])
    # where start = floor(i * in_len / out_len), end = floor((i+1) * in_len / out_len)
    # if end == start, end = start + 1 (PyTorch behavior)
    n = tl.program_id(0)
    c_start = tl.program_id(1) * BLOCK_C
    c_idx = c_start + tl.arange(0, BLOCK_C)
    c_mask = c_idx < C
    for i in range(out_len):
        start = (i * in_len) // out_len
        end = ((i + 1) * in_len) // out_len
        if end == start:
            end = start + 1
        total = tl.zeros([BLOCK_C], dtype=x_ptr.dtype.element_ty)
        cnt = 0
        for k in range(start, end):
            total += tl.load(x_ptr + (n * C + c_idx) * in_len + k, mask=c_mask, other=0)
            cnt += 1
        out_val = total / cnt
        tl.store(out_ptr + (n * C + c_idx) * out_len + i, out_val, mask=c_mask)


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
