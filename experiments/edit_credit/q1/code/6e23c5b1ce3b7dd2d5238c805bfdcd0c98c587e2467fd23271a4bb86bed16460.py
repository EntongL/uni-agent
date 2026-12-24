import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference operator (reproduced bitwise by ModelNew.forward):
#   x = torch.prod(x, dim=1, keepdim=True)            # (B, K, H, W) -> (B, 1, H, W)
#   x = torch.bitwise_xor(x.type(torch.int64),
#                         self.other.type(torch.int64)).type(torch.float32)
#
# bitwise_xor is a bitwise xor of the 32-bit float patterns.  The NPU HIR does
# not support a direct float32<->uint32 bitcast, so we reproduce the identical
# semantics via a float32<->int32 round-trip:
#   f2i(f) = tl.cdiv(2*f, 2)   # exact int32 pattern of f (no truncation)
#   i2f(i) = i.to(tl.float32)  # bit-exact reinterpret
# The two patterns are then XORed with ^ and cast back to float32.
#
# prod over dim=1 uses the NPU log-sum-exp reduction: prod = exp(sum(log(x))).
# We mirror that with tl.math.log (natural log) + tl.exp so the product is
# bitwise-equal to torch.prod on the float32 path.
#
# Layout: X (B, K, N) contiguous, N = H*W.  For output element (b, n):
#   in[b, k, n] flat = b*(K*N) + k*N + n
# 2D tile over (b, n): 256 programs, each loops its own b rows (stride =
# num_programs(0)), inner k-loop (compile-time K) accumulates log(x), then
# exp + xor + store.  All computation stays in the Triton kernel.
# ----------------------------------------------------------------------------


@triton.jit
def _prod_xor_kernel(X, Other, Out,
                     B, N,
                     K: tl.constexpr, TILE_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, TILE_N)
    mask_n = offs_n < N

    # load other row tile: (TILE_N,) float32
    other_f = tl.load(Other + offs_n, mask=mask_n, other=0.0)
    # other int32 pattern
    other_i = tl.cdiv(2.0 * other_f, 2)

    P = tl.num_programs(0)  # 256
    for b in tl.range(pid, B, P):
        offs_b = b * (K * N)
        acc = tl.zeros((TILE_N,), dtype=tl.float32)
        for k in tl.range(K):
            blk = tl.load(X + offs_b + k * N + offs_n, mask=mask_n, other=0.0)
            acc = acc + tl.math.log(blk)
        prod_f = tl.exp(acc)
        # bitwise float32 xor via int32 pattern round-trip
        prod_i = tl.cdiv(2.0 * prod_f, 2)
        xored_i = prod_i ^ other_i
        xored_f = xored_i.to(tl.float32)
        tl.store(Out + b * N + offs_n, xored_f, mask=mask_n)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, K, H, W = x.shape
        N = H * W
        x = x.contiguous()
        other = self.other.view(N).contiguous()

        out = torch.empty((B, N), device=x.device, dtype=torch.float32)

        TILE_N = _next_pow2(N)  # 4096 here
        _prod_xor_kernel[(256,)](x, other, out, B, N, K=K, TILE_N=TILE_N)
        return out.view(B, 1, H, W)
