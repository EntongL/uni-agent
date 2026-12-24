import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear1_relu_kernel(
    x_ptr, w1_ptr, b1_ptr, h_ptr,
    M, IN_F: tl.constexpr, OUT_F: tl.constexpr, BM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    m_start = pid_m * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    x = tl.load(x_ptr + m_idx[:, None] * IN_F + tl.arange(0, IN_F)[None, :],
                mask=m_mask[:, None], other=0.)
    w1_T = tl.load(w1_ptr + tl.arange(0, OUT_F)[None, :] * IN_F + tl.arange(0, IN_F)[:, None])
    h = tl.dot(x, w1_T)
    b1_val = tl.load(b1_ptr + tl.arange(0, OUT_F))
    h = h + b1_val[None, :]
    h = tl.maximum(h, 0.)
    tl.store(h_ptr + m_idx[:, None] * OUT_F + tl.arange(0, OUT_F)[None, :], h,
             mask=m_mask[:, None])


@triton.jit
def _linear2_clamp_kernel(
    h_ptr, w2_ptr, b2_ptr, out_ptr,
    M, clamp_min, clamp_max,
    IN_F: tl.constexpr, OUT_F: tl.constexpr, BM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    m_start = pid_m * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    h = tl.load(h_ptr + m_idx[:, None] * OUT_F + tl.arange(0, OUT_F)[None, :],
                mask=m_mask[:, None], other=0.)
    w2_T = tl.load(w2_ptr + tl.arange(0, IN_F)[None, :] * OUT_F + tl.arange(0, OUT_F)[:, None])
    out_val = tl.dot(h, w2_T)
    b2_val = tl.load(b2_ptr + tl.arange(0, IN_F))
    out_val = out_val + b2_val[None, :]
    out_val = tl.minimum(tl.maximum(out_val, clamp_min), clamp_max)
    tl.store(out_ptr + m_idx[:, None] * IN_F + tl.arange(0, IN_F)[None, :], out_val,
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
