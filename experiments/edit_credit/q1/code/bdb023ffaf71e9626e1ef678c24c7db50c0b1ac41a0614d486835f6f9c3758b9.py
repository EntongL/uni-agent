import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear1_relu_kernel(
    x_ptr, w1_ptr, b1_ptr, h_ptr,
    M, IN_F: tl.constexpr, OUT_F: tl.constexpr, BM: tl.constexpr,
):
    # x: (M, IN_F), w1: (OUT_F, IN_F) row-major
    # h = relu(x @ w1.T + b1)
    pid_m = tl.program_id(0)
    m_start = pid_m * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    # Load x: (BM, IN_F)
    x = tl.load(x_ptr + m_idx[:, None] * IN_F + tl.arange(0, IN_F)[None, :],
                mask=m_mask[:, None], other=0.)

    # Compute h = x @ w1.T using element-wise ops to avoid tl.dot issues on Ascend
    # h[i, j] = sum_k x[i, k] * w1[j, k]
    # Process in chunks of 32 along OUT_F
    BK: tl.constexpr = 32
    for j_start in range(0, OUT_F, BK):
        j_idx = j_start + tl.arange(0, BK)
        # w1_chunk: (BK, IN_F)
        w1_chunk = tl.load(w1_ptr + j_idx[:, None] * IN_F + tl.arange(0, IN_F)[None, :])
        # h_chunk = x @ w1_chunk.T: (BM, BK)
        h_chunk = tl.zeros((BM, BK), dtype=x.dtype)
        for k in range(0, IN_F):
            x_col = tl.load(x_ptr + m_idx * IN_F + k, mask=m_mask, other=0.)
            w1_col = tl.load(w1_ptr + j_idx * IN_F + k)
            h_chunk += x_col[:, None] * w1_col[None, :]
        b1_val = tl.load(b1_ptr + j_idx)
        h_chunk = h_chunk + b1_val[None, :]
        h_chunk = tl.maximum(h_chunk, 0.)
        tl.store(h_ptr + m_idx[:, None] * OUT_F + j_idx[None, :], h_chunk,
                 mask=m_mask[:, None])


@triton.jit
def _linear2_clamp_kernel(
    h_ptr, w2_ptr, b2_ptr, out_ptr,
    M, clamp_min, clamp_max,
    IN_F: tl.constexpr, OUT_F: tl.constexpr, BM: tl.constexpr,
):
    # h: (M, OUT_F), w2: (IN_F, OUT_F) row-major
    # out = clamp(h @ w2.T + b2, clamp_min, clamp_max)
    pid_m = tl.program_id(0)
    m_start = pid_m * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    # Load h: (BM, OUT_F)
    h = tl.load(h_ptr + m_idx[:, None] * OUT_F + tl.arange(0, OUT_F)[None, :],
                mask=m_mask[:, None], other=0.)

    # Compute out = h @ w2.T using element-wise ops
    # out[i, j] = sum_k h[i, k] * w2[j, k]
    BK: tl.constexpr = 32
    for j_start in range(0, IN_F, BK):
        j_idx = j_start + tl.arange(0, BK)
        # w2_chunk: (BK, OUT_F)
        w2_chunk = tl.load(w2_ptr + j_idx[:, None] * OUT_F + tl.arange(0, OUT_F)[None, :])
        # out_chunk = h @ w2_chunk.T: (BM, BK)
        out_chunk = tl.zeros((BM, BK), dtype=h.dtype)
        for k in range(0, OUT_F):
            h_col = tl.load(h_ptr + m_idx * OUT_F + k, mask=m_mask, other=0.)
            w2_col = tl.load(w2_ptr + j_idx * OUT_F + k)
            out_chunk += h_col[:, None] * w2_col[None, :]
        b2_val = tl.load(b2_ptr + j_idx)
        out_chunk = out_chunk + b2_val[None, :]
        out_chunk = tl.minimum(tl.maximum(out_chunk, clamp_min), clamp_max)
        tl.store(out_ptr + m_idx[:, None] * IN_F + j_idx[None, :], out_chunk,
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
        h = torch.empty(M, self._out_f, device=x.device, dtype=x.dtype)
        out = torch.empty(M, self._in_f, device=x.device, dtype=x.dtype)
        BM = 32
        grid = ((M + BM - 1) // BM,)
        _linear1_relu_kernel[grid](
            x, self._w1, self._b1, h,
            M, IN_F=self._in_f, OUT_F=self._out_f, BM=BM,
        )
        _linear2_clamp_kernel[grid](
            h, self._w2, self._b2, out,
            M, self.clamp_min, self.clamp_max,
            IN_F=self._in_f, OUT_F=self._out_f, BM=BM,
        )
        return out
