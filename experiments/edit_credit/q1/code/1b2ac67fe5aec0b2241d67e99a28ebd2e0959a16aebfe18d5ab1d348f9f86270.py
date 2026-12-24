import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_leakyrelu_kernel(X_ptr, OUT_ptr,
                              M, N,
                              negative_slope,
                              BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X_ptr + row * N + cols, mask=mask, other=-float('inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    exp_x = tl.where(mask, exp_x, 0.0)
    sum_exp = tl.sum(exp_x, axis=0)
    sm = exp_x / sum_exp
    # LeakyReLU
    lr = tl.where(sm > 0, sm, sm * negative_slope)
    tl.store(OUT_ptr + row * N + cols, lr, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, negative_slope):
        super().__init__()
        self.input_size = input_size
        self.negative_slope = negative_slope

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        OUT = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_leakyrelu_kernel[(M,)](
            x, OUT, M, N,
            self.negative_slope,
            BLOCK_N=BLOCK_N,
        )
        return OUT
