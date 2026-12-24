import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (from reference Model):
#   x  = prod(x, dim=1, keepdim=True)              # reduce over K (compile-time 3)
#   x  = (x.type(int64)  ^  other.type(int64))     # 64-bit int XOR, broadcast over H
#   x  = x.type(float32)
#
# The reference returns a (M, 1, H*N) tensor (numel = M*H*N); flattening it
# yields the same M*H*N elements this kernel writes into a contiguous
# (M, H*N) buffer.  The reduction dim K is a compile-time constant (3), so the
# product is unrolled as a left-to-right sequential float32 multiply -- the
# exact evaluation order of torch.prod(x, dim=1).
#
# torch's float->int64 cast is truncation toward zero (== tl int64 conversion).
# The 64-bit XOR is done with the elementwise `^` operator on int64 tensors,
# which operates on the full 64-bit two's-complement pattern (identical to a
# 64-bit bitwise XOR).
@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     K: tl.constexpr, N: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row = pid_m * BM + tl.arange(0, BM)
    col = pid_n * BN + tl.arange(0, BN)

    # x is contiguous (M, K, H, N); element (m, k, n) is at ((m * K + k) * N + n).
    base = row[:, None] * (K * N) + col[None, :]
    p = tl.load(x_ptr + base)
    for k in tl.static_range(1, K):
        p = p * tl.load(x_ptr + base + k * N)   # sequential float32 == torch.prod(dim=1)

    # truncating cast to int64, then 64-bit XOR with the broadcasted parameter.
    xi = p.to(tl.int64)
    o = tl.load(other_ptr + col).to(tl.int64)
    res = xi ^ o[None, :]

    tl.store(out_ptr + row[:, None] * N + col[None, :], res.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K, H, N = x.shape
        out = torch.empty((M, H * N), device=x.device, dtype=torch.float32)

        BM = 32
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(H * N, BN))
        _prod_xor_kernel[grid](x, self.other, out, K, H * N, BM=BM, BN=BN)
        return out


batch_size = 128
input_shape = (batch_size, 3, 64, 64)
other_shape = (1, 64, 64)


def get_inputs():
    return [torch.randn(input_shape)]


def get_init_inputs():
    return [input_shape, other_shape]
