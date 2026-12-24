import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.language.extra.cann.libdevice as libdevice


@triton.jit
def _acos_log_softmax_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    num_features,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= batch_size:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < num_features
    x = tl.load(x_ptr + row * num_features + cols, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    a = libdevice.acos(x)
    m = tl.max(a, axis=0)
    e = tl.exp(a - m)
    ssum = tl.sum(e, axis=0)
    out = tl.log(e) - tl.log(ssum)
    tl.store(out_ptr + row * num_features + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        num_features = x.shape[1]
        _acos_log_softmax_kernel[(batch_size,)](
            x,
            out,
            batch_size,
            num_features,
            BLOCK=triton.next_power_of_2(num_features),
        )
        return out
