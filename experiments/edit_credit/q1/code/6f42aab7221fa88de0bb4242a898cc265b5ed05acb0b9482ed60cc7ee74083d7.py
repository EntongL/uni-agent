import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(x_ptr, out_ptr,
                        stride_xm, stride_om,
                        M, N,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * stride_xm

    offs_i = tl.arange(0, BLOCK_SIZE)
    offs_f = offs_i.to(tl.float32)
    val = tl.load(x_ptr + base + offs_i).to(tl.float32)

    # stable ascending argsort (ties resolved by lower index first)
    for i in range(0, BLOCK_SIZE):
        v_i = tl.sum(tl.where(offs_i == i, val, float('-inf')))
        tie_f = tl.sum(tl.where(offs_i == i, offs_f, tl.zeros((), tl.float32)))
        less = (val < v_i)
        eq = (val == v_i) & (offs_f < tie_f)
        rank = tl.sum(tl.where(less | eq, 1.0, 0.0))
        tl.store(out_ptr + base + rank.to(tl.int32), tl.sin(rank))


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
                                  BLOCK_SIZE=triton.next_power_of_2(N))
        return out
