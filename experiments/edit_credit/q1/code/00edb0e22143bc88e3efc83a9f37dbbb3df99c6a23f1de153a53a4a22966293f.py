import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_transpose_kl_kernel(
    in_ptr, t_ptr, out_ptr,
    B, C,
    BLOCK_B: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    b_off = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_col = c_off[:, None]
    b_row = b_off[None, :]
    src_off = c_col * B + b_row
    mask = (c_off < C)[:, None] & (b_off < B)[None, :]
    in_vals = tl.load(in_ptr + src_off, mask=mask, other=0.0)
    t_vals = tl.load(t_ptr + src_off, mask=mask, other=0.0)
    safe_t = tl.where(mask & (t_vals > 0), t_vals, 1.0)
    logt = tl.log(safe_t)
    res = t_vals * (logt - in_vals)
    store_off = b_row * C + c_col
    tl.store(out_ptr + store_off, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, input_log_prob: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
        C, B = input_log_prob.shape
        dev = input_log_prob.device
        dt = input_log_prob.dtype
        out = torch.empty((B, C), device=dev, dtype=dt)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_B = triton.next_power_of_2(B)
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(C, BLOCK_C))
        _kl_transpose_kl_kernel[grid](input_log_prob, target_prob, out, B, C,
                                      BLOCK_B=BLOCK_B, BLOCK_C=BLOCK_C)
        red = self.reduction
        if red == "none":
            return out
        if red == "sum":
            return out.sum()
        return out.mean()
