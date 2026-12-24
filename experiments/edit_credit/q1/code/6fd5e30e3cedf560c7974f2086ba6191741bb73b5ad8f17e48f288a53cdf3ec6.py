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

    offs = tl.arange(0, BLOCK_SIZE)
    val = tl.load(x_ptr + base + offs).to(tl.float32)

    # For each original index i, compute its stable sorted rank and scatter:
    #   rank_i = #{k : val[k] < val[i] or (val[k] == val[i] and k < i)}
    #   out[rank_i] = sin(i)   (argsort result[rank_i] = i, then sin)
    for i in range(0, BLOCK_SIZE):
        v_i = tl.sum(tl.where(offs == i, val, tl.zeros((), tl.float32)))
        before = (val < v_i) | ((val == v_i) & (offs < i))
        rank_i = tl.sum(before.to(tl.int32))
        tl.store(out_ptr + base + rank_i, tl.sin(tl.cast(i, tl.float32)))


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
