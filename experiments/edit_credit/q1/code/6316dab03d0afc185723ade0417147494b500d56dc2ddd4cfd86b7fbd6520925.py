import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_exp_kernel(reim_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Each program covers BLOCK_SIZE output elements.
    # The input complex64 tensor is reinterpreted as an interleaved float32
    # pair stream: flat[2*i] = real_i, flat[2*i+1] = imag_i.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = 2 * offs
    re = tl.load(reim_ptr + base, mask=mask)
    im = tl.load(reim_ptr + base + 1, mask=mask)
    # torch.abs on complex64 == magnitude sqrt(re^2 + im^2)
    mag = tl.sqrt(re * re + im * im)
    val = tl.exp(mag)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        # complex64 (8 bytes/elt) -> interleaved float32 view of length 2*N
        x2 = x.view(torch.float32)
        out = torch.empty(N, dtype=torch.float32, device=x.device)
        if N == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _abs_exp_kernel[grid](x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
