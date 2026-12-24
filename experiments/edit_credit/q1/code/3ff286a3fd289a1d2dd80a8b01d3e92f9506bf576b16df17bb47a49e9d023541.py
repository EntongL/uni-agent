import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(
    X,            # pointer to input (B, F, S) contiguous
    Y,            # pointer to output (B, F2*S) contiguous, F2 = F//2
    B, F, S, F2,  # scalar dims
    KSPLIT,       # number of k-tiles per row (grid axis 1 size)
    BLOCK_K: tl.constexpr,
):
    i = tl.program_id(0)
    kt = tl.program_id(1)

    # global k range for this tile within row i
    k0 = kt * BLOCK_K
    offs_k = k0 + tl.arange(0, BLOCK_K)
    kmask = offs_k < (F2 * S)

    # decompose flat k -> (j, s): k = j*S + s
    j = offs_k // S
    s = offs_k - j * S

    # input base for row i
    row_base = i * (F * S)
    # left  = x[i, j, s]      offset = row_base + j*S + s
    # right = x[i, j+F2, s]   offset = row_base + (j+F2)*S + s
    offL = row_base + offs_k            # j*S + s == offs_k
    offR = row_base + (F2 * S) + offs_k  # (j+F2)*S + s == F2*S + offs_k

    L = tl.load(X + offL, mask=kmask, other=0.0)
    R = tl.load(X + offR, mask=kmask, other=0.0)

    sig = tl.sigmoid(L)
    out = sig * R

    # output flat (B, F2*S): offset = i*(F2*S) + offs_k
    tl.store(Y + i * (F2 * S) + offs_k, out, mask=kmask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        B, F, S = x.shape
        F2 = F // 2
        out_shape = (B, F2 * S)
        Y = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        total_k = F2 * S
        BLOCK_K = 128
        # number of k-tiles per row; pad up to cover total_k
        KSPLIT = triton.cdiv(total_k, BLOCK_K)
        grid = (B, KSPLIT)
        _glu_flatten_kernel[grid](
            x, Y,
            B, F, S, F2,
            KSPLIT,
            BLOCK_K=BLOCK_K,
        )
        return Y


# keep reference entry symbols available for parity tooling
batch_size = 32
in_features = 64
seq_length = 128


def get_inputs():
    x = torch.randn(batch_size, in_features, seq_length)
    return [x]


def get_init_inputs():
    return [in_features]
