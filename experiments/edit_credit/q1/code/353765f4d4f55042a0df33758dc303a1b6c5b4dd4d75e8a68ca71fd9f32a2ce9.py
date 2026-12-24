import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, clamp_min, clamp_max,
    IN_F: tl.constexpr, OUT_F: tl.constexpr, BM: tl.constexpr,
):
    # x: (M, IN_F), w1: (OUT_F, IN_F), b1: (OUT_F,)
    # w2: (IN_F, OUT_F), b2: (IN_F,)
    # out = clamp(relu(x @ w1.T + b1) @ w2.T + b2, clamp_min, clamp_max)
    pid_m = tl.program_id(0)
    m_start = pid_m * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    # Load x: (BM, IN_F)
    x = tl.load(x_ptr + m_idx[:, None] * IN_F + tl.arange(0, IN_F)[None, :],
                mask=m_mask[:, None], other=0.)

    # Compute h = relu(x @ w1.T + b1) element-wise
    # h[i, j] = relu(sum_k x[i, k] * w1[j, k] + b1[j])
    # Then out[i, j2] = clamp(sum_k h[i, k] * w2[j2, k] + b2[j2], clamp_min, clamp_max)
    #
    # To avoid storing h to global memory, compute h in registers.
    # h is (BM, OUT_F). We compute it in chunks.
    # For each chunk of OUT_F (size BK1), compute h_chunk, then use it to compute out.

    # We'll compute h in chunks of BK1 along OUT_F dimension
    BK1: tl.constexpr = 32
    # Accumulate out: (BM, IN_F)
    out_acc = tl.zeros((BM, IN_F), dtype=x.dtype)

    for j_start in range(0, OUT_F, BK1):
        j_idx = j_start + tl.arange(0, BK1)
        # Load w1_chunk: (BK1, IN_F)
        w1_chunk = tl.load(w1_ptr + j_idx[:, None] * IN_F + tl.arange(0, IN_F)[None, :])
        # h_chunk = x @ w1_chunk.T: (BM, BK1)
        # h_chunk[i, j] = sum_k x[i, k] * w1_chunk[j, k]
        h_chunk = tl.zeros((BM, BK1), dtype=x.dtype)
        for k in range(0, IN_F):
            x_col = x[:, k]
            w1_col = w1_chunk[:, k]
            h_chunk += x_col[:, None] * w1_col[None, :]
        b1_val = tl.load(b1_ptr + j_idx)
        h_chunk = h_chunk + b1_val[None, :]
        h_chunk = tl.maximum(h_chunk, 0.)

        # Now compute contribution to out from this h_chunk
        # out[i, j2] += sum_k h_chunk[i, k] * w2[j2, k]
        # w2 is (IN_F, OUT_F), so w2[j2, k] for k in [j_start, j_start+BK1)
        # We need to add h_chunk[i, k] * w2[j2, k] for all j2 in [0, IN_F)
        # This is: h_chunk (BM, BK1) @ w2[:, j_idx].T (BK1, IN_F) -> (BM, IN_F)
        # Load w2 rows for this chunk: (IN_F, BK1)
        w2_chunk = tl.load(w2_ptr + tl.arange(0, IN_F)[:, None] * OUT_F + j_idx[None, :])
        # out_acc += h_chunk @ w2_chunk: (BM, BK1) @ (BK1, IN_F) -> (BM, IN_F)
        for k2 in range(0, BK1):
            out_acc += h_chunk[:, k2][:, None] * w2_chunk[None, :]

    # Add bias and clamp
    b2_val = tl.load(b2_ptr + tl.arange(0, IN_F))
    out_acc = out_acc + b2_val[None, :]
    out_acc = tl.minimum(tl.maximum(out_acc, clamp_min), clamp_max)

    tl.store(out_ptr + m_idx[:, None] * IN_F + tl.arange(0, IN_F)[None, :], out_acc,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self._in_f = in_features
        self._out_f = out_features
        self._w1 = module_dict["linear1"].weight
        self._b1 = module_dict["linear1"].bias
        self._w2 = module_dict["linear2"].weight
        self._b2 = module_dict["linear2"].bias

    def forward(self, x):
        M = x.shape[0]
        out = torch.empty(M, self._in_f, device=x.device, dtype=x.dtype)
        BM = 32
        grid = ((M + BM - 1) // BM,)
        _fused_kernel[grid](
            x, self._w1, self._b1, self._w2, self._b2, out,
            M, self.clamp_min, self.clamp_max,
            IN_F=self._in_f, OUT_F=self._out_f, BM=BM,
        )
        return out
