import torch
import triton
import triton.language as tl


@triton.jit
def _fused_linear_gelu_add_kernel(
    hidden_ptr, wproj_ptr, wgate_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N

    up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=hidden_ptr.dtype)
    gate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=hidden_ptr.dtype)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        rk = k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = rk < K
        h = tl.load(hidden_ptr + rm[:, None] * K + rk[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0)
        wp = tl.load(wproj_ptr + rn[:, None] * K + rk[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0)
        wg = tl.load(wgate_ptr + rn[:, None] * K + rk[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0)
        up_acc += tl.dot(h, tl.trans(wp))
        gate_acc += tl.dot(h, tl.trans(wg))

    bias = tl.load(bias_ptr + rn, mask=mask_n, other=0)
    result = up_acc + gate_acc + bias[None, :]
    # GELU (tanh approximation, matching PyTorch default)
    inner = 0.7978845608028654 * (result + 0.044715 * result * result * result)
    gelu_out = 0.5 * result * (1.0 + tl.math.tanh(inner))

    tl.store(out_ptr + rm[:, None] * N + rn[None, :], gelu_out, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def forward(self, hidden_states, weight_proj, weight_gate, bias):
        M, K = hidden_states.shape
        N = weight_proj.shape[0]
        out = torch.empty((M, N), dtype=hidden_states.dtype, device=hidden_states.device)
        BLOCK_M = 128
        BLOCK_N = 128
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _fused_linear_gelu_add_kernel[grid](hidden_states, weight_proj, weight_gate, bias, out, M, N, K,
                                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
