import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, IN_F, OUT_F, clamp_min, clamp_max,
    BM: tl.constexpr,
):
    # x: (M, IN_F), w1: (OUT_F, IN_F), b1: (OUT_F,)
    # w2: (IN_F, OUT_F), b2: (IN_F,)
    # out = clamp(relu(x @ w1.T + b1) @ w2.T + b2, clamp_min, clamp_max)
    # out shape: (M, IN_F)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    # Load x tile: (BM, IN_F)
    x = tl.load(x_ptr + m_idx[:, None] * IN_F + tl.arange(0, IN_F)[None, :],
                mask=m_mask[:, None], other=0.)

    # Load w1 transposed: w1 is (OUT_F, IN_F), we need (IN_F, OUT_F) for dot
    # Load as (IN_F, OUT_F) by transposing indices
    w1_t = tl.load(w1_ptr + tl.arange(0, IN_F)[None, :] * OUT_F + tl.arange(0, OUT_F)[:, None])
    # w1_t is (OUT_F, IN_F) -> we need (IN_F, OUT_F)
    # Actually w1_ptr[i*IN_F + j] for w1[i,j] where i in [0,OUT_F), j in [0,IN_F)
    # We want w1_t[j, i] = w1[i, j] = w1_ptr[i*IN_F + j]
    # So w1_t at [j, i] = w1_ptr[i * IN_F + j]
    # Let's reload properly:
    w1_tile = tl.load(w1_ptr + tl.arange(0, OUT_F)[:, None] * IN_F + tl.arange(0, IN_F)[None, :])
    # w1_tile is (OUT_F, IN_F), we need (IN_F, OUT_F) for x @ w1_tile
    # h = x @ w1_tile.T -> use tl.trans
    h = tl.dot(x, tl.trans(w1_tile))  # (BM, OUT_F)

    b1_val = tl.load(b1_ptr + tl.arange(0, OUT_F))
    h = h + b1_val[None, :]
    h = tl.maximum(h, 0.)  # ReLU

    # Now out = h @ w2.T + b2, w2 is (IN_F, OUT_F)
    # out column block: pid_n * BN_N to (pid_n+1) * BN_N, BN_N = IN_F (full)
    # w2 is (IN_F, OUT_F), we need w2.T which is (OUT_F, IN_F)
    # out_tile = h @ w2.T -> (BM, IN_F)
    w2_tile = tl.load(w2_ptr + tl.arange(0, IN_F)[:, None] * OUT_F + tl.arange(0, OUT_F)[None, :])
    # w2_tile is (IN_F, OUT_F), we need (OUT_F, IN_F)
    out_val = tl.dot(h, tl.trans(w2_tile))  # (BM, IN_F)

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
        grid = ((M + BM - 1) // BM, 1)
        _fused_kernel[grid](
            x, self._w1, self._b1, self._w2, self._b2, out,
            M, self._in_f, self._out_f, self.clamp_min, self.clamp_max,
            BM=BM,
        )
        return out
