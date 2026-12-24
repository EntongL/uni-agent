import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_scale_kernel(
    X_ptr, W_ptr, OUT_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Elementwise op y = relu(x) * w, w a broadcast 0-dim scalar tensor.
    # Fixed grid of programs; each program strides over its assigned tiles so a
    # modest grid covers an arbitrarily large flattened elementwise tensor.
    start_pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    w = tl.load(W_ptr)  # scalar, loaded once and reused across all elements

    step = num_progs * BLOCK_SIZE
    for blk in tl.range(0, (n_elements + step - 1) // step):
        block_start = blk * step + start_pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(X_ptr + offsets, mask=mask)
        xr = tl.maximum(x, tl.zeros_like(x))  # ReLU
        y = xr * w
        tl.store(OUT_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x, weight):
        src = x.contiguous()
        x_flat = src.reshape(-1)
        out_flat = torch.empty_like(x_flat)
        n = x_flat.numel()
        if n == 0:
            return out_flat.reshape(x.shape)
        BLOCK_SIZE = 256
        # Fixed launch grid of 256 programs (per instructions); tiles looped in-kernel.
        _relu_scale_kernel[(256,)](x_flat, weight, out_flat, n, BLOCK_SIZE=BLOCK_SIZE)
        return out_flat.reshape(x.shape)


def get_inputs():
    batch_size = 128
    input_size = 256
    weight = torch.tensor(2.0)
    return [torch.randn(batch_size, input_size), weight]


def get_init_inputs():
    return []
