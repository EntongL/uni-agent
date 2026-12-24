import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator: unsqueeze(x,1) -> Q=K=V=(B,1,D) -> SDPA(no mask, dropout 0, scale)
#           -> squeeze(_,1) -> (B,D)
#
# With Q == K == V and no mask every key gets the same scaled score, so the
# softmax over the (single) key token is the uniform weight 1/K.  The value
# aggregation is therefore the mean of the value rows, which for the single
# token equals x itself.  The whole thing is implemented in one Triton kernel:
# it loads the row, computes the scaled self-dot score, applies a stable
# softmax over the key axis, and aggregates the value.  All reference
# unsqueeze/squeeze reshaping is reproduced inside the kernel with tl.reshape,
# so forward() only allocates the output and launches.
# ---------------------------------------------------------------------------


@triton.jit
def _attention_kernel(x_ptr, out_ptr,
                      B: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
                      scale,
                      BLOCK_D: tl.constexpr):
    b = tl.program_id(0)

    offs_d = tl.arange(0, BLOCK_D)
    offs_s = tl.arange(0, S)
    dmask = offs_d < D
    smask = offs_s < S

    # ---- reshape the flat (D) row to the unsqueezed (S, D) query/key/value
    row = tl.load(x_ptr + b * D + offs_d, mask=dmask, other=0.0)
    v = tl.reshape(row, (S, D))                  # value, (S, D)

    # ---- scaled scores S_s[s, k] = scale * dot(Q[s,:], K[k,:]) ----
    q = tl.sum(v * v, axis=1)                    # ||row||^2, broadcast to (S, S)
    scores = q[:, None] * scale                  # (S, S), uniform across keys

    # ---- numerically stable softmax over the key axis (axis 1) ----
    m = tl.max(scores, axis=1)                   # (S,)
    e = tl.exp(scores - m[:, None])              # (S, S)
    w = e / tl.sum(e, axis=1)[:, None]           # (S, S) uniform attention

    # ---- value aggregation: out = w @ V  (== row for uniform weights) ----
    o = tl.sum(w[:, :, None] * v[None, :, :], axis=1)   # (S, D)

    # ---- reshape back to the flat (D) row (the reference squeeze) ----
    o1d = tl.reshape(o, (D,))
    tl.store(out_ptr + b * D + offs_d, o1d, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B = x.shape[0]
        D = x.shape[1]
        S = 1                                     # unsqueeze(x, 1) -> (B, 1, D)
        dev = x.device

        out = torch.empty((B, D), device=dev, dtype=x.dtype)

        BLOCK_D = 16
        while BLOCK_D < D:
            BLOCK_D = BLOCK_D * 2

        _attention_kernel[(B,)](
            x, out,
            B=B, S=S, D=D,
            scale=self.scaling_factor,
            BLOCK_D=BLOCK_D,
        )
        return out
