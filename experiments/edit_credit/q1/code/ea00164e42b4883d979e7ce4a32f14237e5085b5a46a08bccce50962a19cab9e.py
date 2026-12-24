import torch
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    x_ptr, out_ptr,
    M, N, K,
    R,
    multiplier,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K

    src_n = pid_n // R
    x_row = x_ptr + pid_m * N * K + src_n * K + offs_k
    out_row = out_ptr + pid_m * (N * R) * K + pid_n * K + offs_k

    x = tl.load(x_row, mask=mask_k, other=0.0)
    y = x * multiplier
    tl.store(out_row, y, mask=mask_k)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_times, multiplier):
        super().__init__()
        self.input_size = input_size
        self.repeat_times = repeat_times
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        R = self.repeat_times
        out = torch.empty((M, N * R, K), device=x.device, dtype=x.dtype)

        BLOCK_K = triton.next_power_of_2(max(K, 1))
        grid = (M, N * R)
        _mul_repeat_interleave_kernel[grid](
            x, out, M, N, K, R, self.multiplier,
            BLOCK_K=BLOCK_K,
        )
        return out
