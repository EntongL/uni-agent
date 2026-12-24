import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_avgpool1d_kernel(x_ptr, out_ptr, cols, kernel_size,
                              BLOCK: tl.constexpr):
    row = tl.program_id(0)
    o = tl.program_id(1)
    x_base = x_ptr + row * cols
    start = o * kernel_size
    offs = tl.arange(0, BLOCK)
    mask = offs < kernel_size
    vals = tl.load(x_base + start + offs, mask=mask, other=0.0)
    sig = tl.sigmoid(vals)
    result = tl.sum(sig) / kernel_size
    out_len = (cols - kernel_size) // kernel_size + 1
    tl.store(out_ptr + row * out_len + o, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, pool_kernel_size):
        super().__init__()
        self.input_size = input_size
        self.kernel_size = pool_kernel_size

    def forward(self, x):
        x = x.contiguous()
        was_1d = x.dim() == 1
        if was_1d:
            x2 = x.unsqueeze(0)
        else:
            x2 = x
        rows = x2.shape[0]
        cols = x2.shape[1]
        out_len = (cols - self.kernel_size) // self.kernel_size + 1
        out = torch.empty((rows, out_len), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(self.kernel_size)
        _sigmoid_avgpool1d_kernel[(rows, out_len)](
            x2, out, cols, self.kernel_size, BLOCK=BLOCK,
        )
        if was_1d:
            return out[0]
        return out
