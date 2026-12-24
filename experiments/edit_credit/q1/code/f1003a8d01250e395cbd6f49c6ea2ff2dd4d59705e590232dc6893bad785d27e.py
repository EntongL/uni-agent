import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(
    x_ptr, out_ptr,
    R0, S1,
    sx0, sx1,
    BR: tl.constexpr,
    BS: tl.constexpr,
):
    # reduce over axis 0 (R0), output indexed by S1; one program per column block
    pid_s = tl.program_id(0)
    offs_s = pid_s * BS + tl.arange(0, BS)
    offs_r = tl.arange(0, BR)
    r_mask = offs_r < R0
    s_mask = offs_s < S1
    base = x_ptr + offs_r[:, None] * sx0 + offs_s[None, :] * sx1
    x = tl.load(base, mask=r_mask[:, None] & s_mask[None, :], other=0.0)
    acc = tl.reduce(x, 0, tl.add)  # (BS,)
    tl.store(out_ptr + offs_s, acc, mask=s_mask)


@triton.jit
def _sum_dim1_kernel(
    x_ptr, out_ptr,
    R0, S1,
    sx0, sx1,
    BR: tl.constexpr,
    BS: tl.constexpr,
):
    # reduce over axis 1 (S1), output indexed by R0; one program per row block
    pid_r = tl.program_id(0)
    offs_r = pid_r * BR + tl.arange(0, BR)
    offs_s = tl.arange(0, BS)
    r_mask = offs_r < R0
    s_mask = offs_s < S1
    base = x_ptr + offs_r[:, None] * sx0 + offs_s[None, :] * sx1
    x = tl.load(base, mask=r_mask[:, None] & s_mask[None, :], other=0.0)
    acc = tl.reduce(x, 1, tl.add)  # (BR,)
    tl.store(out_ptr + offs_r, acc, mask=r_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        x = x.contiguous()
        R0, R1 = x.shape[0], x.shape[1]
        sx0, sx1 = R1, 1
        BR = triton.next_power_of_2(R0)
        BS = triton.next_power_of_2(R1)

        if self.dim == 0:
            out = torch.empty((R1,), device=x.device, dtype=x.dtype)
            _sum_dim0_kernel[(triton.cdiv(R1, BS),)](
                x, out, R0, R1, sx0, sx1, BR=BR, BS=BS,
            )
        else:
            out = torch.empty((R0,), device=x.device, dtype=x.dtype)
            _sum_dim1_kernel[(triton.cdiv(R0, BR),)](
                x, out, R0, R1, sx0, sx1, BR=BR, BS=BS,
            )
        return out
