import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr,
                     N,
                     K,  # reduction dim (channels)
                     BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = n < N

    base = x_ptr + pid_m * (K * N)
    acc = tl.full((BLOCK_N,), 1.0, dtype=tl.float32)
    for kk in range(0, K):
        offs = base + (kk * N + n)
        val = tl.load(offs, mask=nmask, other=0.0)
        acc = acc * val

    other = tl.load(other_ptr + n, mask=nmask, other=0.0)

    # Reproduce the reference exactly with value conversions (no bitcast):
    #   int64_trunc(prod_f32)  ^  int64_trunc(other_f32)   ->  float32
    # torch .type(torch.int64) on a float truncates toward zero; .to(int64)
    # (no bitcast) does the same via LLVM fptosi.  The XOR must run at 64-bit
    # width so negative sign-extension bits match torch's int64 XOR.
    a64 = acc.to(tl.int64)
    b64 = other.to(tl.int64)
    x64 = a64 ^ b64
    out_f = x64.to(tl.float32)

    tl.store(out_ptr + pid_m * N + n, out_f, mask=nmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K, H, W = x.shape
        N = H * W
        out = torch.empty((M, 1, H, W), dtype=torch.float32, device=x.device)
        out_view = out.view(M, N)
        other = self.other.reshape(N)

        BLOCK_N = 64
        grid = (M, triton.cdiv(N, BLOCK_N))
        _prod_xor_kernel[grid](
            x, other, out_view,
            N, K,
            BLOCK_N=BLOCK_N,
        )
        return out
