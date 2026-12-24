import torch
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(x_ptr, out_ptr, total, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    base = p * BLOCK
    idx = base + tl.arange(0, BLOCK)
    mask = idx < total
    v = tl.load(x_ptr + idx, mask=mask, other=0.0)
    tl.store(out_ptr + idx, tl.maximum(v, 0.0), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels=3, out_channels=16, kernel_size=3,
                 stride=2, padding=1, output_padding=1, bias=True):
        super(ModelNew, self).__init__()
        self.deconv = torch.nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
            output_padding=output_padding, bias=bias)

    def forward(self, x):
        y = self.deconv(x)
        ry = torch.empty_like(y)
        total = y.numel()
        BLOCK = 1024
        _relu_kernel[(total // BLOCK + 1,)](y, ry, total, BLOCK=BLOCK)
        return torch.nn.functional.max_pool2d(ry, kernel_size=2, stride=2)
