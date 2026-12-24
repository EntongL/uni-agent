import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(x_ptr, out_ptr, channels, height, width, block_size: tl.constexpr):
    # output shape: (batch, height, width, channels)
    # out[b, h, w, c] = x[b, c, h, w] ^ x[b, (c+1)%channels, h, w]
    batch_idx = tl.program_id(0)
    h_idx = tl.program_id(1)
    w_idx = tl.program_id(2)
    c_idx = tl.program_id(3)

    # value at channel c
    x_base = x_ptr + ((batch_idx * channels + c_idx) * height + h_idx) * width
    val = tl.load(x_base + w_idx)

    # value at channel (c+1) % channels
    c_next = (c_idx + 1) % channels
    x_next_base = x_ptr + ((batch_idx * channels + c_next) * height + h_idx) * width
    val_next = tl.load(x_next_base + w_idx)

    result = val ^ val_next

    out_idx = ((batch_idx * height + h_idx) * width + w_idx) * channels + c_idx
    tl.store(out_ptr + out_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, height, width, channels), dtype=x.dtype, device=x.device)
        grid = (batch_size, height, width, channels)
        _permute_xor_kernel[grid](x, out, channels, height, width, block_size=1)
        return out
