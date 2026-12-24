import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr,
                        stride_xm, stride_om,
                        M, N,
                        BLOCK_SIZE: tl.constexpr,
                        CHUNK: tl.constexpr):
    row = tl.program_id(0)
    base = row * stride_xm

    offs = tl.arange(0, BLOCK_SIZE)
    val = tl.load(x_ptr + base + offs).to(tl.float32)
    val_j = val[None, :]  # (1, N)
    offs_j = offs[None, :]  # (1, N)

    acc = tl.zeros((BLOCK_SIZE,), tl.int32)
    for i_start in range(0, BLOCK_SIZE, CHUNK):
        ci = tl.arange(0, CHUNK) + i_start
        val_i = val[ci][:, None]  # (CHUNK, 1)
        ci_2d = ci[:, None]  # (CHUNK, 1)
        before = (val_i < val_j) | ((val_i == val_j) & (ci_2d < offs_j))
        acc += tl.sum(before.to(tl.int32), axis=0)  # (N,)

    tl.store(out_ptr + base + offs, tl.sin(acc.to(tl.float32)))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        M, N = x.shape
        grid = (M,)
        _argsort_sin_kernel[grid](x, out, x.stride(0), out.stride(0), M, N,
                                  BLOCK_SIZE=triton.next_power_of_2(N),
                                  CHUNK=32)
        return out
