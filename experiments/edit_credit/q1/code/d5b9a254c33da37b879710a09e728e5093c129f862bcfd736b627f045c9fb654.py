import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_avgpool1d_kernel(x_ptr, out_ptr, input_size, kernel_size,
                              BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    x_base = x_ptr + batch * input_size
    # output length = input_size - kernel_size + 1
    out_len = input_size - kernel_size + 1
    for o in range(0, out_len):
        offs = tl.arange(0, BLOCK)
        mask = offs < kernel_size
        vals = tl.load(x_base + o + offs, mask=mask, other=0.0)
        sig = tl.sigmoid(vals)
        result = tl.sum(sig) / kernel_size
        tl.store(out_ptr + batch * out_len + o, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, pool_kernel_size):
        super().__init__()
        self.input_size = input_size
        self.kernel_size = pool_kernel_size

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        out_len = self.input_size - self.kernel_size + 1
        out = torch.empty((batch, out_len), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(self.kernel_size)
        _sigmoid_avgpool1d_kernel[(batch,)](
            x, out, self.input_size, self.kernel_size, BLOCK=BLOCK,
        )
        return out
