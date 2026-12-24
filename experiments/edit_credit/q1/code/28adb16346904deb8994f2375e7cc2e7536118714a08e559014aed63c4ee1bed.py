import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kernel(x_ptr, out_ptr, n_elements,
                    BLOCK: tl.constexpr):
    num_programs = tl.num_programs(0)
    for tile_id in range(0, tl.cdiv(n_elements, BLOCK), num_programs):
        offs = tile_id * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.sigmoid(x)
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sigmoid_prod_kernel(x_ptr, out_ptr, M, N,
                         BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    x = tl.load(x_ptr + pid_m * N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    y = tl.sigmoid(x)
    prod = tl.exp(tl.sum(tl.log(y + 1e-38), axis=0))
    tl.store(out_ptr + pid_m, prod.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def _sigmoid(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (256,)
        _sigmoid_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

    def _sigmoid_prod(self, x):
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        grid = (M,)
        _sigmoid_prod_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out

    def forward(self, x):
        h1 = self.fc1(x)
        h1 = self._sigmoid(h1)
        h2 = self.fc2(h1)
        out = self._sigmoid_prod(h2)
        return out
