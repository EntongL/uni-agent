import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, clamp_min, clamp_max,
    BM: tl.constexpr, IN_F: tl.constexpr, OUT_F: tl.constexpr,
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

    # Load w1 as (IN_F, OUT_F) by indexing w1_ptr[j * OUT_F + i] for w1_T[i, j]
    # w1 is stored as (OUT_F, IN_F): w1[i, j] at w1_ptr[i * IN_F + j]
    # We want w1_T[j, i] = w1[i, j] = w1_ptr[i * IN_F + j]
    # So load: row index j (0..IN_F), col index i (0..OUT_F)
    # w1_T[j, i] = w1_ptr[i * IN_F + j]
    w1_T = tl.load(w1_ptr + tl.arange(0, OUT_F)[None, :] * IN_F + tl.arange(0, IN_F)[:, None])
    # w1_T shape: (IN_F, OUT_F)
    h = tl.dot(x, w1_T)  # (BM, OUT_F)

    b1_val = tl.load(b1_ptr + tl.arange(0, OUT_F))
    h = h + b1_val[None, :]
    h = tl.maximum(h, 0.)

    # w2 is (IN_F, OUT_F): w2[i, j] at w2_ptr[i * OUT_F + j]
    # We want w2_T[j, i] = w2[i, j] = w2_ptr[i * OUT_F + j]
    # w2_T shape: (OUT_F, IN_F)
    w2_T = tl.load(w2_ptr + tl.arange(0, OUT_F)[None, :] * IN_F + tl.arange(0, IN_F)[:, None])
    # Wait, that's the same as w1_T pattern. Let me reconsider.
    # w2 is (IN_F, OUT_F). w2[i, j] where i in [0,IN_F), j in [0,OUT_F)
    # w2_ptr[i * OUT_F + j]
    # We need h @ w2.T where h is (BM, OUT_F) and w2.T is (OUT_F, IN_F)
    # w2.T[j, i] = w2[i, j] = w2_ptr[i * OUT_F + j]
    # So w2_T[j, i] = w2_ptr[i * OUT_F + j], shape (OUT_F, IN_F)
    w2_T = tl.load(w2_ptr + tl.arange(0, IN_F)[None, :] * OUT_F + tl.arange(0, OUT_F)[:, None])
    # w2_T shape: (OUT_F, IN_F)
    out_val = tl.dot(h, w2_T)  # (BM, IN_F)

    n_idx = tl.arange(0, IN_F)
    b2_val = tl.load(b2_ptr + n_idx)
    out_val = out_val + b2_val[None, :]
    out_val = tl.minimum(tl.maximum(out_val, clamp_min), clamp_max)

    tl.store(out_ptr + m_idx[:, None] * IN_F + n_idx[None, :], out_val,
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
        out = torch.empty(x.shape[0], self._in_f, device=x.device, dtype=x.dtype)
        M = x.shape[0]
        BM = 32
        grid = ((M + BM - 1) // BM,)
        _fused_kernel[grid](
            x, self._w1, self._b1, self._w2, self._b2, out,
            M, self.clamp_min, self.clamp_max,
            BM=BM, IN_F=self._in_f, OUT_F=self._out_f,
        )
        return out
