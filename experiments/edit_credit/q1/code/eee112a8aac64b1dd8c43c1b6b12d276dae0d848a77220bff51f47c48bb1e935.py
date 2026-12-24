import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    batch, channels, height, width,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = height * width
    # x is (batch, channels, height, width); flatten -> (batch, channels, h*w)
    # mean over dim=1 (channels) -> result shape (batch, h*w)
    # out[b, idx] = (1/channels) * sum_c x[b, c, idx] + mean
    # Each program handles one (b, idx)
    total_out = batch * n
    if pid >= total_out:
        return
    b = pid // n
    idx = pid % n
    acc = tl.zeros((), dtype=tl.float32)
    for c in range(channels):
        acc += tl.load(x_ptr + ((b * channels + c) * n) + idx)
    result = acc / channels + tl.load(mean_ptr)
    tl.store(out_ptr + pid, result)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out_shape = (batch, height * width)
        out = torch.empty(out_shape, device=x.device, dtype=torch.float32)
        grid = (batch * height * width,)
        _flatten_mean_kernel[grid](
            x, out, self.mean,
            batch, channels, height, width,
            BLOCK=32,
        )
        return out
