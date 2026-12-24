import torch
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_transpose_kernel(
    X_ptr, Out_ptr,
    B, C_in, T,
    K, S, P,
    num_out_pos,
    BLOCK_T: tl.constexpr,
    BLOCK_O: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_o = tl.program_id(2)

    t_start = pid_t * BLOCK_T
    t_offs = t_start + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T

    o_start = pid_o * BLOCK_O
    o_offs = o_start + tl.arange(0, BLOCK_O)
    o_mask = o_offs < num_out_pos

    # For output position o, the window in the original channel dim (C_in=3)
    # starts at: win_start_c = o * S - P
    # We need to average over K positions in the channel dim.
    # x[b, c, t] where c is the channel (size C_in=3), t is time (size T=128)
    # After transpose(1,2): x_t[b, t, c], AvgPool1d on last dim c
    # out_pool[b, t, o] = mean over c in window
    # Final out[b, o, t] = out_pool[b, t, o]

    # For each (o, t) pair, compute sum of valid x[b, c, t] for c in window / K
    # Window for output o: c ranges from (o*S - P) to (o*S - P + K - 1)
    # Valid c must be in [0, C_in)

    # Since C_in=3, K=3, S=2, P=1, num_out_pos=2
    # o=0: c in [-1, 0, 1] -> valid: 0, 1 (but count_include_pad=True so divide by K=3)
    # o=1: c in [1, 2, 3] -> valid: 1, 2 (divide by K=3)

    # General approach: for each o, loop over k in [0, K)
    # c = o*S - P + k, valid if 0 <= c < C_in
    # sum += x[b, c, t] if valid else 0
    # result = sum / K  (count_include_pad=True)

    # Load x values: x[b, c, t] for needed c values
    # c indices needed: for o in [o_start, o_start+BLOCK_O), k in [0,K)
    # c = o*S - P + k

    # We'll accumulate: for each k in range(K), add contribution
    # For a given k, c = o*S - P + k
    # This varies with o, so we need to handle it carefully.

    # Since BLOCK_O is small and K is small, let's just do it directly.
    # For this specific case: C_in=3, K=3, S=2, P=1
    # o=0: loads x[b,0,t] + x[b,1,t] (c=-1 is pad)
    # o=1: loads x[b,1,t] + x[b,2,t] (c=3 is pad)

    # General kernel: iterate over k
    acc = tl.zeros((BLOCK_O, BLOCK_T), dtype=X_ptr.dtype.element_ty)
    for k in tl.range(0, K):
        # c_base for each o: c = o_offs * S - P + k
        c_vals = o_offs * S - P + k  # shape (BLOCK_O,)
        # valid mask for c
        c_valid = (c_vals >= 0) & (c_vals < C_in)  # shape (BLOCK_O,)

        # Load x[b, c_vals[:,None], t_offs[None,:]] where valid
        # x layout: (B, C_in, T), stride: (C_in*T, T, 1)
        # address = X_ptr + pid_b * (C_in * T) + c * T + t
        c_expanded = c_vals[:, None]  # (BLOCK_O, 1)
        t_expanded = t_offs[None, :]  # (1, BLOCK_T)
        mask_2d = c_valid[:, None] & t_mask[None, :]  # (BLOCK_O, BLOCK_T)

        x_vals = tl.load(X_ptr + pid_b * (C_in * T) + c_expanded * T + t_expanded, mask=mask_2d, other=0.0)
        acc += x_vals

    # Divide by K (count_include_pad=True)
    acc = acc / K

    # Store to out[b, o, t]: out layout (B, num_out_pos, T)
    # address = Out_ptr + pid_b * (num_out_pos * T) + o * T + t
    store_mask = o_mask[:, None] & t_mask[None, :]
    out_addr = Out_ptr + pid_b * (num_out_pos * T) + o_offs[:, None] * T + t_offs[None, :]
    tl.store(out_addr, acc, mask=store_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C_in, T = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        # Output length after pool on dim of size C_in:
        # num_out_pos = (C_in + 2*P - K) // S + 1
        num_out_pos = (C_in + 2 * P - K) // S + 1

        out = torch.empty((B, num_out_pos, T), dtype=x.dtype, device=x.device)

        BLOCK_T = 64
        BLOCK_O = max(1, triton.next_power_of_2(num_out_pos))

        grid = (B, triton.cdiv(T, BLOCK_T), triton.cdiv(num_out_pos, BLOCK_O))
        _avgpool1d_transpose_kernel[grid](
            x, out,
            B, C_in, T,
            K, S, P,
            num_out_pos,
            BLOCK_T=BLOCK_T,
            BLOCK_O=BLOCK_O,
        )
        return out
