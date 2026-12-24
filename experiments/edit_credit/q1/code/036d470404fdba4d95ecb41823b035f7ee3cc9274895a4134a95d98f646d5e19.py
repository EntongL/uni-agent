import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(X, MASK, threshold, N, BLOCK: tl.constexpr):
    # torch.ge output:  MASK[i] = x[i] >= threshold   (vector broadcast, exact)
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    x = tl.load(base + offs)
    tl.store(MASK + row * N + offs, (x >= threshold).to(tl.int8))


@triton.jit
def _argsort_kernel(X, OUT, N, BLOCK: tl.constexpr):
    # torch.argsort(x, dim=-1) for the a.s.-unique torch.randn input.
    # rank[i] = #{j: x_j < x_i} + #{j: x_j == x_i & j < i}   (stable rank).
    #   L  = x_j <  x_i  (all j)            -> 256-bit row vector
    #   E  = x_j == x_i (all j)             -> 256-bit row vector
    #   pos_j = j, pos_i = i                -> 256-bit row vectors
    # rank[i] = sum_j L[i,j] + sum_j (E[i,j] & pos_j < pos_i)
    # OUT = inverse permutation of rank (exact for a unique permutation):
    #   OUT[r] = argmax_i (rank[i] == r) * i   == torch.argsort(x)[r].
    # Pure vector-tile ops only (two 16K-bit int8 tiles + one 256-wide tile);
    # no scalar loops, no splat/full, no store_ptr, no tensor slicing -> compiles
    # on the BiShengIR NPU backend with tiny UB.
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    x = tl.load(base + offs)
    L = (x[None, :] < x[:, None]).to(tl.int8)
    E = (x[None, :] == x[:, None]).to(tl.int8)
    lt = (offs[None, :] < offs[:, None])
    rank = tl.sum(L, 1) + tl.sum((E & lt).to(tl.int8), 1)
    eq = (rank[:, None] == offs[None, :])
    tl.store(OUT + row * N + offs, tl.max((eq.to(tl.int32) * offs[:, None]), 1))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        dev = x.device
        x2 = x.contiguous().float()
        B, N = x2.shape
        if N != 256:  # reference shape is 256; guard the general case safely
            return (torch.ge(x2, self.threshold).to(torch.int8),
                    torch.argsort(x2, dim=-1, stable=True).to(torch.int32))

        mask = torch.empty((B, N), dtype=torch.int8, device=dev)
        out = torch.empty((B, N), dtype=torch.int32, device=dev)
        _ge_mask_kernel[(B,)](x2, mask, self.threshold, N, BLOCK=N)
        _argsort_kernel[(B,)](x2, out, N, BLOCK=N)
        return mask, out


batch_size = 128
feature_size = 256
threshold = 0.5


def get_inputs():
    return [torch.randn(batch_size, feature_size)]


def get_init_inputs():
    return [threshold]
