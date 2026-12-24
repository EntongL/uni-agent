import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr,
                       clip_value,
                       M, N, SD,
                       OUT_STRIDE_S, OUT_STRIDE_M, OUT_STRIDE_N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    in_ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    vals = tl.load(in_ptrs, mask=mask, other=0.0)
    vals = tl.minimum(tl.maximum(vals, -clip_value), clip_value)

    # out[s, m, n] for s in 0..2
    for s in tl.static_range(3):
        out_ptrs = out_ptr + s * OUT_STRIDE_S + offs_m[:, None] * OUT_STRIDE_M + offs_n[None, :] * OUT_STRIDE_N
        tl.store(out_ptrs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        SD = self.stack_dimension
        clip_value = self.clip_value

        if SD == 0:
            shape = (3, M, N)
            strides = (M * N, N, 1)
        elif SD == 1:
            shape = (M, 3, N)
            strides = (3 * N, N, 1)
        else:
            shape = (M, N, 3)
            strides = (N * 3, 3, 1)

        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        out_strides = torch.tensor(strides).to(device=x.device, dtype=torch.int64)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _clip_stack_kernel[grid](
            x, out, clip_value,
            M, N, SD,
            out_strides[0], out_strides[1], out_strides[2],
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
