import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim_kernel(
    x_ptr,
    out_ptr,
    R0, R1, S0, S1,
    sx0, sx1, so0, so1,
    dim,
    BLOCK_R: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_s = tl.program_id(1)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)

    r_mask = offs_r < R0
    s_mask = offs_s < S1

    if dim == 0:
        # reduce over axis 0 (R0), output indexed by S1
        base = x_ptr + offs_r[:, None] * sx0 + offs_s[None, :] * sx1
        x = tl.load(base, mask=r_mask[:, None] & s_mask[None, :], other=0.0)
        acc = tl.sum(x, 0)  # -> (BLOCK_S,)
        o = out_ptr + offs_s * so1
        tl.store(o, acc, mask=s_mask)
    else:
        # reduce over axis 1 (S1), output indexed by R0
        base = x_ptr + offs_r[:, None] * sx0 + offs_s[None, :] * sx1
        x = tl.load(base, mask=r_mask[:, None] & s_mask[None, :], other=0.0)
        acc = tl.sum(x, 1)  # -> (BLOCK_R,)
        o = out_ptr + offs_r * so0
        tl.store(o, acc, mask=r_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        R0, R1 = shp[0], shp[1]
        sx0, sx1 = R1, 1

        if self.dim == 0:
            out_shape = [R1]
            out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
            so0, so1 = 0, 1
            S0, S1 = 1, R1
            R = R0
            BLOCK_R = triton.next_power_of_2(R0)
            BLOCK_S = triton.next_power_of_2(R1)
            grid = (1, triton.cdiv(R1, BLOCK_S))
        else:
            out_shape = [R0]
            out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
            so0, so1 = 1, 0
            S0, S1 = R0, 1
            BLOCK_R = triton.next_power_of_2(R0)
            BLOCK_S = triton.next_power_of_2(R1)
            grid = (triton.cdiv(R0, BLOCK_R), 1)

        _sum_dim_kernel[grid](
            x, out,
            R0, R1, S0, S1,
            sx0, sx1, so0, so1,
            self.dim,
            BLOCK_R=BLOCK_R,
            BLOCK_S=BLOCK_S,
        )
        return out
