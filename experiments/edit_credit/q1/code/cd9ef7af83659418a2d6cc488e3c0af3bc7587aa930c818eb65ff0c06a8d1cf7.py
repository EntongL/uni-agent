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
    # IEEE NaN self-inequality idiom: (val != val) is True iff val is NaN.
    # Mirrors torch.isnan(torch.log(x)) without requiring tl.isnan.
    isnan_res = lx != lx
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
        MAX_BLOCK = 1024
        if n_elements <= MAX_BLOCK:
            bs = max(1, triton.next_power_of_2(n_elements))
        else:
            bs = MAX_BLOCK
        grid = (triton.cdiv(n_elements, bs),)
        _log_isnan_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=bs)
        return out
