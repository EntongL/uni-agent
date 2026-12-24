import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_avgpool1d_kernel(x_ptr, out_ptr, signal_len, kernel_size,
                              BLOCK: tl.constexpr):
    # one program per output position of a single 1D signal
    o = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < kernel_size
    vals = tl.load(x_ptr + o + offs, mask=mask, other=0.0)
    sig = tl.sigmoid(vals)
    result = tl.sum(sig) / kernel_size
    tl.store(out_ptr + o, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, pool_kernel_size):
        super().__init__()
        self.input_size = input_size
        self.kernel_size = pool_kernel_size

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            signal_len = x.shape[0]
            out_len = signal_len - self.kernel_size + 1
            out = torch.empty((out_len,), dtype=x.dtype, device=x.device)
            BLOCK = triton.next_power_of_2(self.kernel_size)
            _sigmoid_avgpool1d_kernel[(out_len,)](
                x, out, signal_len, self.kernel_size, BLOCK=BLOCK,
            )
            return out
        # 2D: [batch, channels] -> AvgPool1d over last dim
        batch = x.shape[0]
        signal_len = x.shape[1]
        out_len = signal_len - self.kernel_size + 1
        out = torch.empty((batch, out_len), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(self.kernel_size)
        _sigmoid_avgpool1d_kernel[(batch * out_len,)](
            x, out, signal_len, self.kernel_size, BLOCK=BLOCK,
        )
        return out
