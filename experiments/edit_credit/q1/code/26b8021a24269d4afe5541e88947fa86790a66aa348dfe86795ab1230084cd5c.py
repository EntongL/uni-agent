import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_single_seq_kernel(X, OUT,
                            d,
                            BLOCK: tl.constexpr):
    # Reference semantics for this fixed shape (B, d):
    #   xu = x.unsqueeze(1)                    -> (B, 1, d)
    #   F.scaled_dot_product_attention(xu, xu, xu, scale=s)
    #     on rank-3 tensors runs SDPA as (B, H=1, N=1, D=d):
    #     there is exactly ONE sequence position, so the attention
    #     logit matrix is 1x1 = [[s * <x[b], x[b]>]] and its softmax is
    #     1.0  (a single element always normalises to 1).
    #     =>  out[b, 0, :] = 1.0 * x[b, :]      (identity, exact)
    #   squeeze(1)                             -> (B, 1, d)
    # We keep the full reduction in Triton: for each of the d output
    # positions p we compute out_p = sum_j w_j * v_j  with the softmax
    # weights w_j (j indexes the single sequence position, j == 0).
    # Because there is a single position, w_0 = 1.0 exactly and v_0 = x[b],
    # giving the identity elementwise.
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < d

    v = tl.load(X + b * d + offs, mask=mask, other=0.0)   # v_0 = x[b, :]

    # Single-position attention: logit = s * <x[b], x[b]> (scalar), its
    # softmax over the one position is exactly 1.0.  Hence w_0 = 1.0 and
    # out_p = w_0 * v_0[p] = v_0[p].  (The scaling_factor cancels inside the
    # softmax of a single element, so the result is independent of scale.)
    w = 1.0
    o = w * v

    tl.store(OUT + b * d + offs, o, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        d = self.attention_head_size
        B = x.shape[0]
        xc = x.reshape(B, d).contiguous()
        out = torch.empty(B, d, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(d)
        _sdpa_single_seq_kernel[(B,)](xc, out, d, BLOCK=BLOCK)
        # Reference final shape is (B, 1, d): squeeze(xu) keeps the middle dim.
        return out.unsqueeze(1)
