import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused row-wise softmax over a contiguous inner axis of length D1 followed by
# elementwise sigmoid. One program per row; each row is one contiguous memory span.
# The full operator math (max / shift / exp / normalize / sigmoid) runs in Triton.
@triton.jit
def _fused_softmax_sigmoid_rows(XR_ptr, OR_ptr, D1, BLOCK_D1: tl.constexpr):
    row_i64 = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK_D1)
    lane_valid = lane < D1
    row_base = row_i64 * D1
    x_win = tl.load(XR_ptr + (row_base + lane), mask=lane_valid, other=float('-inf'))
    lane_ceiling = tl.max(x_win, axis=0)
    stabilized = x_win - lane_ceiling
    boltzmann_unnorm = tl.exp(stabilized)
    denom_acc = tl.sum(boltzmann_unnorm, axis=0)
    prob_lane = boltzmann_unnorm / denom_acc
    sigmoid_gate = tl.sigmoid(prob_lane)
    tl.store(OR_ptr + (row_base + lane), sigmoid_gate, mask=lane_valid)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out_dtype = x.dtype
        logical_shape = tuple(x.shape)
        rank = x.dim()

        # Relocate logical reduction axis (index one) to the physically innermost
        # contiguous lane so each launched row-program owns one uninterrupted span.
        plane_c = x.movedim(1, -1).contiguous()
        d1 = int(logical_shape[1])
        leading_components = [
            int(logical_shape[slot]) for slot in (list(range(0, 1)) + list(range(2, rank)))
        ]
        row_count = plane_c.numel() // d1
        row_plane = plane_c.reshape(row_count, d1)
        out_plane = torch.empty(row_plane.shape, dtype=out_dtype, device=x.device)
        resident_count = int(row_count)
        lane_block_p2 = int(triton.next_power_of_2(d1))
        if (resident_count > 0) and (d1 > 0):
            _fused_softmax_sigmoid_rows[(resident_count,)](
                row_plane,
                out_plane,
                d1,
                BLOCK_D1=lane_block_p2,
            )
        rebuilt_plane = out_plane.reshape(leading_components + [d1])
        return rebuilt_plane.movedim(-1, 1).contiguous().to(out_dtype)
