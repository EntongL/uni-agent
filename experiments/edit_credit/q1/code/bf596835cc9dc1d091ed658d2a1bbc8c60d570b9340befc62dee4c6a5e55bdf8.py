import torch
import torch.nn as nn
import triton
import triton.language as tl


LOG2E: tl.constexpr = 1.4426950408889634  # 1/ln(2)


@triton.jit
def _softmax_sigmoid_f32_kernel(X_ptr, OUT_ptr,
                                N,
                                BLOCK_N: tl.constexpr):
    """Kernel for float32 inputs/outputs using exp2 for softmax."""
    pid_m = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_row = tl.load(X_ptr + pid_m * N + cols, mask=mask, other=float('-inf'))

    # Softmax using exp2: exp(x) = exp2(x * log2(e))
    x_max = tl.max(x_row, axis=0)
    # (x - max) * log2(e) then exp2
    scaled = (x_row - x_max) * 1.4426950408889634
    x_exp2 = tl.exp2(scaled)
    x_sum = tl.sum(x_exp2, axis=0)
    sm = x_exp2 / x_sum

    # Sigmoid: 1 / (1 + exp(-sm)) = 1 / (1 + exp2(-sm * log2(e)))
    neg_scaled = -sm * 1.4426950408889634
    out = 1.0 / (1.0 + tl.exp2(neg_scaled))

    tl.store(OUT_ptr + pid_m * N + cols, out, mask=mask)


@triton.jit
def _softmax_sigmoid_direct_f32_kernel(X_ptr, OUT_ptr,
                                       N,
                                       BLOCK_N: tl.constexpr):
    """Kernel for float32 inputs/outputs using direct exp."""
    pid_m = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_row = tl.load(X_ptr + pid_m * N + cols, mask=mask, other=float('-inf'))

    # Softmax with direct exp
    x_max = tl.max(x_row, axis=0)
    x_exp = tl.exp(x_row - x_max)
    x_sum = tl.sum(x_exp, axis=0)
    sm = x_exp / x_sum

    # Sigmoid with direct exp
    out = 1.0 / (1.0 + tl.exp(-sm))

    tl.store(OUT_ptr + pid_m * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_shape = x.shape
        N = x_shape[-1]
        M = x.numel() // N
        x_contig = x.contiguous()
        x_2d = x_contig.reshape(M, N)
        out_2d = torch.empty_like(x_2d)

        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)

        if x.dtype == torch.float32:
            _softmax_sigmoid_direct_f32_kernel[grid](x_2d, out_2d, N, BLOCK_N=BLOCK_N)
        elif x.dtype == torch.bfloat16:
            # Compute in fp32, store bf16
            x_f32 = x_2d.to(torch.float32)
            out_f32 = torch.empty_like(x_f32)
            _softmax_sigmoid_direct_f32_kernel[grid](x_f32, out_f32, N, BLOCK_N=BLOCK_N)
            out_2d = out_f32.to(torch.bfloat16)
        elif x.dtype == torch.float16:
            x_f32 = x_2d.to(torch.float32)
            out_f32 = torch.empty_like(x_f32)
            _softmax_sigmoid_direct_f32_kernel[grid](x_f32, out_f32, N, BLOCK_N=BLOCK_N)
            out_2d = out_f32.to(torch.float16)
        else:
            x_f32 = x_2d.to(torch.float32)
            out_f32 = torch.empty_like(x_f32)
            _softmax_sigmoid_direct_f32_kernel[grid](x_f32, out_f32, N, BLOCK_N=BLOCK_N)
            out_2d = out_f32.to(x.dtype)

        return out_2d.reshape(x_shape)
