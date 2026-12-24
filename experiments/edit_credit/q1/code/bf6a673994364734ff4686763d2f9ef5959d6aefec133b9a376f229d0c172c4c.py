import torch
import triton
import triton.language as tl


@triton.jit
def _log_isnan_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    lx = tl.log(x)
    isnan_res = tl.isnan(lx)
    tl.store(OUT + offsets, isnan_res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        x = x.contiguous()
        out_shape = x.shape
        n_elements = x.numel()
        out = torch.empty(out_shape, dtype=torch.bool, device=x.device)
        if n_elements == 0:
            return out
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 128
        # pick a block size that is a power of two and not exceeding n is fine;
        # grid computed via cdiv, no min() wrap
        if n_elements <= BLOCK_SIZE:
            bs = max(1, triton.next_power_of_2(n_elements))
        else:
            bs = BLOCK_SIZE
        grid = (triton.cdiv(n_elements, bs),)
        _log_isnan_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=bs)
        return out
