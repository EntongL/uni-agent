import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    start_pid = tl.program_id(0)
    step_size = tl.num_programs(0)
    for start in tl.range(start_pid, tl.cdiv(n_elements, BLOCK_SIZE), step_size):
        block_index = start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = block_index < n_elements
        x = tl.load(X + block_index, mask=mask)
        result = tl.log(1.0 + tl.exp(x))
        tl.store(OUT + block_index, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_detached = torch.detach(x)
        out = torch.empty_like(x_detached)
        x_flat = x_detached.reshape(-1)
        out_flat = out.reshape(-1)
        n_elements = x_flat.numel()
        BLOCK_SIZE = 32
        _softplus_kernel[(256,)](x_flat, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
