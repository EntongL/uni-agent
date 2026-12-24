import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_leakyrelu_kernel(X_ptr, OUT_ptr,
                              M, N,
                              negative_slope,
                              BLOCK_SIZE_N: tl.constexpr):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask = cols < N

    # Load with mask, use -inf for out-of-bounds so exp gives 0
    x = tl.load(X_ptr + row_idx * N + cols, mask=mask, other=float('-inf'))

    # Softmax along dim=1 (columns)
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    # Masked positions have exp(-inf - x_max) = exp(-inf) = 0, so sum is correct
    x_sum = tl.sum(x_exp, axis=0)
    softmax_out = x_exp / x_sum

    # LeakyReLU (softmax outputs are positive, but implement correctly)
    result = tl.where(softmax_out > 0, softmax_out, negative_slope * softmax_out)

    tl.store(OUT_ptr + row_idx * N + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, negative_slope):
        super().__init__()
        self.negative_slope = negative_slope
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        OUT = torch.empty_like(x)
        BLOCK_SIZE_N = triton.next_power_of_2(N)
        _softmax_leakyrelu_kernel[(M,)](
            x, OUT,
            M, N,
            self.negative_slope,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
        )
        return OUT
