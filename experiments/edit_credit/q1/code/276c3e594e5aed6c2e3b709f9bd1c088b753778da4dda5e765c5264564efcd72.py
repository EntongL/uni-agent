import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(
    x_ptr, out_ptr,
    R0, S1,
    sx0, sx1,
    BLOCK_R: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    # reduce over axis 0 (R0), output indexed by S1
    pid_s = tl.program_id(0)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_r = tl.arange(0, BLOCK_R)
    r_mask = offs_r < R0
    s_mask = offs_s < S1
    base = x_ptr + offs_r[:, None] * sx0 + offs_s[None, :] * sx1
    x = tl.load(base, mask=r_mask[:, None] & s_mask[None, :], other=0.0)
    acc = tl.sum(x, 0)  # -> (BLOCK_S,)
    tl.store(out_ptr + offs_s, acc, mask=s_mask)


@triton.jit
def _sum_dim1_kernel(
    x_ptr, out_ptr,
    R0, S1,
    sx0, sx1,
    BLOCK_R: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    # reduce over axis 1 (S1), output indexed by R0
    pid_r = tl.program_id(0)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_s = tl.arange(0, BLOCK_S)
    r_mask = offs_r < R0
    s_mask = offs_s < S1
    base = x_ptr + offs_r[:, None] * sx0 + offs_s[None, :] * sx1
    x = tl.load(base, mask=r_mask[:, None] & s_mask[None, :], other=0.0)
    acc = tl.sum(x, 1)  # -> (BLOCK_R,)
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
        BLOCK_R = triton.next_power_of_2(R0)
        BLOCK_S = triton.next_power_of_2(R1)

        if self.dim == 0:
            out = torch.empty((R1,), device=x.device, dtype=x.dtype)
            _sum_dim0_kernel[(triton.cdiv(R1, BLOCK_S),)](
                x, out, R0, R1, sx0, sx1,
                BLOCK_R=BLOCK_R, BLOCK_S=BLOCK_S,
            )
        else:
            out = torch.empty((R0,), device=x.device, dtype=x.dtype)
            _sum_dim1_kernel[(triton.cdiv(R0, BLOCK_R),)](
                x, out, R0, R1, sx0, sx1,
                BLOCK_R=BLOCK_R, BLOCK_S=BLOCK_S,
            )
        return out
