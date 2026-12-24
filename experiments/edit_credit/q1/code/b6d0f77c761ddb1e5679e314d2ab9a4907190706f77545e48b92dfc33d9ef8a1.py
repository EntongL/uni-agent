import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_dot_kernel(x_ptr, w_ptr, part_ptr, N,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + offs, mask=mask)

    sw = tl.where(w > 0, 1.0, tl.where(w < 0, -1.0, 0.0))
    prod = tl.where(mask, x * sw, 0.0)
    part = tl.sum(prod, axis=0)
    tl.store(part_ptr + pid, part)


@triton.jit
def _reduce_add_kernel(part_ptr, b_ptr, out_ptr, N,
                       NP: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    roffs = tl.arange(0, NP)
    parts = tl.load(part_ptr + roffs, mask=roffs < NP, other=0.0)
    dot = tl.sum(parts, axis=0)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    b = tl.load(b_ptr + offs, mask=mask)
    sb = tl.where(b > 0, 1.0, tl.where(b < 0, -1.0, 0.0))
    res = tl.where(mask, dot + sb, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size
        self.param_dict = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(input_size, requires_grad=True)),
                "bias": nn.Parameter(torch.randn(input_size, requires_grad=True)),
            }
        )

    def forward(self, x):
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]
        N = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty(N, device=x.device, dtype=x.dtype)

        TILE = 128
        nprog = (N + TILE - 1) // TILE
        parts = torch.empty(nprog, device=x.device, dtype=x.dtype)

        TB = triton.next_power_of_2(TILE)
        _sign_dot_kernel[(nprog,)](
            x_flat, weight, parts, N, BLOCK_SIZE=TB,
        )
        _reduce_add_kernel[(1,)](
            parts, bias, out, N,
            NP=triton.next_power_of_2(nprog),
            BLOCK_SIZE=triton.next_power_of_2(N),
        )
        return out.reshape(x.shape)
