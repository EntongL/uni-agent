import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_prod_kernel(x_ptr, out_ptr, M, N,
                         BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    x = tl.load(x_ptr + pid_m * N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    y = tl.sigmoid(x)
    prod = tl.exp(tl.sum(tl.log(y + 1e-38), axis=0))
    tl.store(out_ptr + pid_m, prod)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        h1 = torch.sigmoid(self.fc1(x.float()))
        h2 = self.fc2(h1).float()
        M, N = h2.shape
        out = torch.empty((M,), dtype=torch.float32, device=h2.device)
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        grid = (M,)
        _sigmoid_prod_kernel[grid](h2, out, M, N, BLOCK_N=BLOCK_N)
        return out
