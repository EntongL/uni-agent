import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batch_flip_kernel(x_ptr, out_ptr,
                       B, N,
                       BLOCK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)

    src_b = B - 1 - pid_b
    n0 = pid_t * BLOCK
    off = n0 + tl.arange(0, BLOCK)
    mask = off < N

    xflat = tl.reshape(x_ptr, (1, B * N))
    oflat = tl.reshape(out_ptr, (1, B * N))

    xs = tl.load(xflat + src_b * N + off, mask=mask, other=0.0)
    tl.store(oflat + pid_b * N + off, xs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B = x.shape[0]
        N = x.numel() // B
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (B, triton.cdiv(N, BLOCK))
        _batch_flip_kernel[grid](x, out, B, N, BLOCK=BLOCK)
        return out


def get_inputs():
    x = torch.randn(16, 1, 256, 256)
    return [x]


def get_init_inputs():
    return [0.0]
