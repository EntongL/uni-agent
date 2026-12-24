import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _activation_transform_store_intermediate(
    IN_ptr, OUT_ptr,
    TOTAL,
    nslope,
    CSZ: tl.constexpr,
):
    pid_i = tl.program_id(0)
    base_offs_i = pid_i * CSZ
    offs_line_i = base_offs_i + tl.arange(0, CSZ)
    guard_line_i = offs_line_i < TOTAL
    fetched_raw_i = tl.load(IN_ptr + offs_line_i, mask=guard_line_i, other=0.0)
    expm1_materialized_i = tl.exp(fetched_raw_i) - 1.0
    gated_polynomial_i = tl.where(expm1_materialized_i > 0.0, expm1_materialized_i, expm1_materialized_i * nslope)
    tl.store(OUT_ptr + offs_line_i, gated_polynomial_i, mask=guard_line_i)


@triton.jit
def _projected_tile_materializer(
    ACTIV_PTR, WEIGHT_PTR, LINEARB_PTR, MODELB_PTR, DEST_PTR,
    ROWS_M, COLS_N, DEPTH_K,
    RP: tl.constexpr, CQ: tl.constexpr, DK_STEP: tl.constexpr,
):
    tile_row_origin_p = tl.program_id(0) * RP
    tile_col_origin_q = tl.program_id(1) * CQ

    row_lane_offsets_p = tile_row_origin_p + tl.arange(0, RP)
    col_lane_offsets_q = tile_col_origin_q + tl.arange(0, CQ)

    row_admissibility_p = row_lane_offsets_p < ROWS_M
    col_admissibility_q = col_lane_offsets_q < COLS_N

    accumulator_surface_pq = tl.zeros((RP, CQ), dtype=torch.float32)

    for depth_cursor in range(0, DEPTH_K, DK_STEP):
        depth_lane_offsets_k = depth_cursor + tl.arange(0, DK_STEP)
        depth_admissibility_k = depth_lane_offsets_k < DEPTH_K

        activation_fetch_gate_pq = row_admissibility_p[:, None] & depth_admissibility_k[None, :]
        activation_segment_p = tl.load(
            ACTIV_PTR + row_lane_offsets_p[:, None] * DEPTH_K + depth_lane_offsets_k[None, :],
            mask=activation_fetch_gate_pq, other=0.0,
        )

        # weight layout is out_features x in_features => [col, depth]
        weight_fetch_gate_qk = col_admissibility_q[None, :] & depth_admissibility_k[:, None]
        weight_segment_kq = tl.load(
            WEIGHT_PTR + col_lane_offsets_q[None, :] * DEPTH_K + depth_lane_offsets_k[:, None],
            mask=weight_fetch_gate_qk, other=0.0,
        )

        accumulator_surface_pq = tl.dot(activation_segment_p, weight_segment_kq, accumulator_surface_pq)

    linear_bias_lane_q = tl.load(LINEARB_PTR + col_lane_offsets_q, mask=col_admissibility_q, other=0.0)
    model_bias_lane_q = tl.load(MODELB_PTR + col_lane_offsets_q, mask=col_admissibility_q, other=0.0)
    fused_bias_broadcast_rowq = (linear_bias_lane_q + model_bias_lane_q)[None, :]
    accumulator_surface_pq = accumulator_surface_pq + fused_bias_broadcast_rowq

    destination_store_gate_pq = row_admissibility_p[:, None] & col_admissibility_q[None, :]
    tl.store(
        DEST_PTR + row_lane_offsets_p[:, None] * COLS_N + col_lane_offsets_q[None, :],
        accumulator_surface_pq,
        mask=destination_store_gate_pq,
    )


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope, bias_shape):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._stored_scalar_gate = float(negative_slope)
        self._depth_features = int(in_features)
        self._projection_columns = int(out_features)

    def forward(self, observation):
        rows_m = observation.shape[0]
        depth_k = observation.shape[1]
        cols_n = self._projection_columns

        activated_intermediate_buffer = torch.empty_like(observation, memory_format=torch.contiguous_format)
        projected_destination_buffer = torch.empty(
            (rows_m, cols_n),
            device=observation.device,
            dtype=observation.dtype,
            memory_format=torch.contiguous_format,
        )

        activation_element_count = rows_m * depth_k
        activation_partition_capacity = 1024
        activation_launch_geometry = (triton.cdiv(activation_element_count, activation_partition_capacity),)
        _activation_transform_store_intermediate[activation_launch_geometry](
            observation,
            activated_intermediate_buffer,
            activation_element_count,
            self._stored_scalar_gate,
            CSZ=activation_partition_capacity,
        )

        projection_row_partition = max(16, min(triton.next_power_of_2(rows_m), 32))
        projection_col_partition = max(16, min(triton.next_power_of_2(cols_n), 32))
        projection_depth_partition = max(16, min(triton.next_power_of_2(depth_k), 32))

        projection_launch_geometry = (
            triton.cdiv(rows_m, projection_row_partition),
            triton.cdiv(cols_n, projection_col_partition),
        )
        _projected_tile_materializer[projection_launch_geometry](
            activated_intermediate_buffer,
            self.linear.weight,
            self.linear.bias,
            self.bias,
            projected_destination_buffer,
            rows_m,
            cols_n,
            depth_k,
            RP=projection_row_partition,
            CQ=projection_col_partition,
            DK_STEP=projection_depth_partition,
        )

        return projected_destination_buffer
