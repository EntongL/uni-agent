import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    # decompose row = b*H*W + h*W + w
    HW = H * W
    b = row // HW
    rem = row - b * HW
    h = rem // W
    w = rem - h * W

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C

    # x[b, c, h, w] = ((b*C + c)*H + h)*W + w
    base = ((b * C) * H + h) * W + w
    ptrs = x_ptr + base + offs * (H * W)
    a = tl.load(ptrs, mask=mask, other=0.0)
    a = tl.abs(a)

    # cosine_similarity(a, zeros_like(a), dim=C)
    num = tl.sum(a * 0.0, 0)          # a * b with b = 0
    na = tl.sqrt(tl.sum(a * a, 0))
    nb = tl.sqrt(tl.sum(0.0, 0))      # norm of zeros = 0

    den = na * nb + eps
    val = num / den
    val = tl.where(den == 0.0, 0.0, val)

    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        eps = 1e-8
        BLOCK_SIZE = triton.next_power_of_2(C)
        _cosine_sim_kernel[(B * H * W,)](
            x, out, B, C, H, W, eps, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
