import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Single fused kernel for the whole reference chain:
#     out = fc2( hardtanh( softmax( relu( fc1(x) ) ) ) )
#
#   x: (M, K), W1: (H, K), b1: (H,)      fc1 -> (M, H)
#   softmax over H, hardtanh(-1, 1)
#   W2: (C, H), b2: (C,)                 fc2 -> (M, C)
#
# One program per output row m.  All arithmetic is done as explicit fp32
# reductions (elementwise multiply + fp32 accumulate) to mirror the reference
# numerics closely.  K and H are powers of two so no masks are needed.
#
# The K-loop runs per 64-wide hidden chunk (CHUNK) so the only live
# accumulation tile is (BLOCK_C, CHUNK) instead of (BLOCK_C, H); this keeps the
# compiler's uniform-data (local) buffer well within the NPU limit.
# ---------------------------------------------------------------------------
@triton.jit
def _fused_linear_relu_softmax_hardtanh_linear_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, K, H, C,
    CHUNK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    m = tl.program_id(0)

    offs_c = tl.arange(0, BLOCK_C)

    # ---- fc1 + relu, per hidden chunk:  pre[m, h] = max( sum_k x[m,k]*W1[h,k] + b1[h], 0 )
    pre = tl.zeros((BLOCK_C, CHUNK), dtype=tl.float32)
    for h0 in range(0, H, CHUNK):
        offs_h = h0 + tl.arange(0, CHUNK)
        for k in range(0, K):
            xv = tl.load(x_ptr + m * K + k)                 # scalar
            w1v = tl.load(w1_ptr + offs_h * K + k)          # (CHUNK,)
            pre += xv[None, :] * w1v[None, :]
        bias1 = tl.load(b1_ptr + offs_h)                    # (CHUNK,)
        pre = tl.maximum(pre + bias1[None, :], 0.0)         # ReLU

    # ---- softmax over the hidden (H) axis (axis=1), then hardtanh(-1, 1)
    mmax = tl.max(pre, axis=1)                              # (BLOCK_C,)
    e = tl.exp(pre - mmax[:, None])                         # (BLOCK_C, CHUNK)
    denom = tl.sum(e, axis=1)                               # (BLOCK_C,)
    s = e / denom[:, None]                                  # (BLOCK_C, CHUNK)
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)                # Hardtanh

    # ---- fc2: out[m, c] = sum_h s[m, h] * W2[c, h] + b2[c]
    w2 = tl.load(w2_ptr + offs_c[:, None] * H + tl.arange(0, BLOCK_H)[None, :])
    w2c = tl.reshape(w2, (BLOCK_C, CHUNK, BLOCK_H // CHUNK))   # (BLOCK_C, CHUNK, nchunks)
    out = tl.sum(s[:, :, None] * w2c, axis=1)              # (BLOCK_C, nchunks)
    out = tl.sum(out, axis=1)                              # (BLOCK_C,)
    bias2 = tl.load(b2_ptr + offs_c)                       # (BLOCK_C,)
    out = out + bias2

    tl.store(out_ptr + m * C + offs_c, out.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        C = self.num_classes

        out = torch.empty((M, C), device=x.device, dtype=x.dtype)
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_C = triton.next_power_of_2(C)
        CHUNK = 64
        grid = (M,)
        _fused_linear_relu_softmax_hardtanh_linear_kernel[grid](
            x,
            self.fc1.weight,
            self.fc1.bias,
            self.fc2.weight,
            self.fc2.bias,
            out,
            M, K, H, C,
            CHUNK=CHUNK,
            BLOCK_H=BLOCK_H,
            BLOCK_C=BLOCK_C,
        )
        return out
