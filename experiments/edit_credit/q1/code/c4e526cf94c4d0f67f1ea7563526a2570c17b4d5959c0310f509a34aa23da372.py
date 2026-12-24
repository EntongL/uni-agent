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
    # Mirrors torch.isnan(torch.log(x)) elementwise without requiring tl.isnan.
    isnan_res = (lx != lx).to(tl.int8)
    tl.store(OUT + offsets, isnan_res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        orig_shape = x.shape
        dev = x.device
        n_elements = x.numel()
        x_flat = x.reshape(-1)
        out_flat = torch.empty(n_elements, dtype=torch.int8, device=dev)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log_isnan_kernel[grid](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        out = out_flat.reshape(orig_shape).to(torch.bool)
        return out
