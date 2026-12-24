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
    # Elementwise op y = relu(x) * w, with w a broadcast 0-dim scalar tensor.
    # Fixed grid of programs; each program advances over its assigned tiles so a
    # modest grid still covers an arbitrarily large flattened elementwise tensor.
    start_pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    block_size = BLOCK_SIZE

    w = tl.load(W_ptr)  # scalar, loaded once and reused across all elements

    offs_base = start_pid * block_size
    for block_start in tl.range(offs_base, n_elements, num_progs * block_size):
        offsets = block_start + tl.arange(0, block_size)
        mask = offsets < n_elements
        x = tl.load(X_ptr + offsets, mask=mask)
        xr = tl.maximum(x, tl.zeros_like(x))  # ReLU
        y = xr * w
        tl.store(OUT_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x, weight):
        src = x.contiguous()
        out_flat = torch.empty_like(src.reshape(-1))
        x_flat = src.reshape(-1)
        n = x_flat.numel()
        BLOCK_SIZE = 256
        # Fixed launch grid (small program count, loops cover full element range).
        grid = 256
        if n == 0:
            return out_flat.reshape(x.shape)
        # Cap so grid * BLOCK tile-stride stepping still terminates (always does via range).
        _relu_scale_kernel[(grid,)](x_flat, weight, out_flat, n, BLOCK_SIZE=BLOCK_SIZE)
        return out_flat.reshape(x.shape)


def get_inputs():
    batch_size = 128
    input_size = 256
    weight = torch.tensor(2.0)
    return [torch.randn(batch_size, input_size), weight]


def get_init_inputs():
    return []
