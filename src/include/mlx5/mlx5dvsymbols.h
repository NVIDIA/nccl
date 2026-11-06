/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_MLX5DV_SYMBOLS_H_
#define NCCL_MLX5DV_SYMBOLS_H_

#ifdef NCCL_BUILD_MLX5DV
#include <infiniband/mlx5dv.h>
#else
#include "mlx5/mlx5dvcore.h"
#endif

#include "nccl.h"

/* MLX5 Direct Verbs Function Pointers*/
struct ncclMlx5dvSymbols {
  bool (*mlx5dv_internal_is_supported)(struct ibv_device* device);
  int (*mlx5dv_internal_get_data_direct_sysfs_path)(struct ibv_context* context, char* buf, size_t buf_len);
  /* DMA-BUF support */
  struct ibv_mr* (*mlx5dv_internal_reg_dmabuf_mr)(struct ibv_pd* pd, uint64_t offset, size_t length, uint64_t iova,
                                                  int fd, int access, int mlx5_access);
  int (*mlx5dv_internal_query_device)(struct ibv_context* ctx_in, struct mlx5dv_context* attrs_out);
  struct ibv_qp* (*mlx5dv_internal_create_qp)(struct ibv_context* context, struct ibv_qp_init_attr_ex* qp_attr,
                                              struct mlx5dv_qp_init_attr* mlx5_qp_attr);
  /* DevX object support */
  struct mlx5dv_devx_obj* (*mlx5dv_internal_devx_obj_create)(struct ibv_context* context, const void* in, size_t inlen,
                                                             void* out, size_t outlen);
  int (*mlx5dv_internal_devx_obj_query)(struct mlx5dv_devx_obj* obj, const void* in, size_t inlen, void* out,
                                        size_t outlen);
  int (*mlx5dv_internal_devx_obj_destroy)(struct mlx5dv_devx_obj* obj);
  int (*mlx5dv_internal_devx_qp_query)(struct ibv_qp* qp, const void* in, size_t inlen, void* out, size_t outlen);
};

/* Constructs MLX5 direct verbs symbols per rdma-core linking or dynamic loading mode */
ncclResult_t buildMlx5dvSymbols(struct ncclMlx5dvSymbols* mlx5dvSymbols);

#endif  // NCCL_MLX5DV_SYMBOLS_H_
