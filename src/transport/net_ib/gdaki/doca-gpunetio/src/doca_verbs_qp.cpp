/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <malloc.h>
#include <stdio.h>
#include <errno.h>
#include <unistd.h>
#include <stdlib.h>
#include <mutex>
#include <time.h>
#include <chrono>
#include <random>
#include <string.h>
#include <stdexcept>

#include "host/doca_verbs.h"
#include "host/mlx5_prm.h"
#include "host/mlx5_ifc.h"

#include "doca_internal.hpp"
#include "doca_verbs_device_attr.hpp"
#include "doca_verbs_srq.hpp"
#include "doca_verbs_cq.hpp"
#include "doca_verbs_qp.hpp"
#include "doca_verbs_net_wrapper.h"
#include "common/doca_gpunetio_verbs_def.h"
#include "doca_verbs_qp_sdk_wrapper.h"

#define USER_INDEX_MSB_8BITS_MASK 0xFF000000
#define DOCA_VERBS_LOG_OCTOWORD_SIZE 4
#define DOCA_VERBS_OCTOWORD_SIZE (1U << DOCA_VERBS_LOG_OCTOWORD_SIZE)
#define DOCA_VERBS_DATA_SEG_SIZE_IN_BYTES sizeof(struct doca_internal_mlx5_wqe_data_seg)
#define DOCA_VERBS_LOG_WQEBB_SIZE 6
#define DOCA_VERBS_WQEBB_SIZE (1U << DOCA_VERBS_LOG_WQEBB_SIZE)
#define MAX(a, b) std::max(a, b)
#define QP_ATTR(_mask) (DOCA_VERBS_QP_ATTR_##_mask)
#define PRIV_DOCA_MAC_BYTE_LENGTH 6
#define PRIV_DOCA_VERBS_PORT_NUM 1
#define PRIV_DOCA_GID_BYTE_LENGTH 16

enum {
    PRIV_DOCA_MLX5_QP_OPT_PARAM_RRE = (1 << 1),
    PRIV_DOCA_MLX5_QP_OPT_PARAM_RAE = (1 << 2),
    PRIV_DOCA_MLX5_QP_OPT_PARAM_RWE = (1 << 3),
    PRIV_DOCA_MLX5_QP_OPT_PARAM_PKEY_INDEX = (1 << 4),
    PRIV_DOCA_MLX5_QP_OPT_PARAM_MIN_RNR_NAK = (1 << 6),
    PRIV_DOCA_MLX5_QP_OPT_PARAM_LAG_TX_PORT_AFFINITY = (1 << 15),
    PRIV_DOCA_MLX5_QP_OPT_PARAM_PORT_NUM = (1 << 16),
    PRIV_DOCA_MLX5_QP_OPT_DSCP = (1 << 17),
    PRIV_DOCA_MLX5_QP_OPT_SGID_INDEX = (1 << 23),
};

enum doca_verbs_qp_state_mod {
    DOCA_VERBS_QP_RST2INIT,
    DOCA_VERBS_QP_INIT2INIT,
    DOCA_VERBS_QP_INIT2RTR,
    DOCA_VERBS_QP_RTR2RTS,
    DOCA_VERBS_QP_RTS2RTS,
};

/*********************************************************************************************************************
 * Helper functions
 *********************************************************************************************************************/

namespace {

constexpr uint32_t sc_verbs_qp_doorbell_size = 64;
constexpr uint8_t sc_verbs_qp_log_rq_stride_shift = 4;
constexpr uint32_t sc_verbs_mac_addr_len = 6;
constexpr uint32_t sc_verbs_mac_addr_2msbytes_len = 2;
constexpr uint32_t sc_verbs_log_msg_max = 30;

using create_qp_in = uint32_t[MLX5_ST_SZ_DW(create_qp_in)];
using create_qp_out = uint32_t[MLX5_ST_SZ_DW(create_qp_out)];

using rst2init_qp_in = uint32_t[MLX5_ST_SZ_DW(rst2init_qp_in)];
using rst2init_qp_out = uint32_t[MLX5_ST_SZ_DW(rst2init_qp_out)];

using init2init_qp_in = uint32_t[MLX5_ST_SZ_DW(init2init_qp_in)];
using init2init_qp_out = uint32_t[MLX5_ST_SZ_DW(init2init_qp_out)];

using init2rtr_qp_in = uint32_t[MLX5_ST_SZ_DW(init2rtr_qp_in)];
using init2rtr_qp_out = uint32_t[MLX5_ST_SZ_DW(init2rtr_qp_out)];

using rtr2rts_qp_in = uint32_t[MLX5_ST_SZ_DW(rtr2rts_qp_in)];
using rtr2rts_qp_out = uint32_t[MLX5_ST_SZ_DW(rtr2rts_qp_out)];

using rts2rts_qp_in = uint32_t[MLX5_ST_SZ_DW(rts2rts_qp_in)];
using rts2rts_qp_out = uint32_t[MLX5_ST_SZ_DW(rts2rts_qp_out)];

using qp_2err_in = uint32_t[MLX5_ST_SZ_DW(qp_2err_in)];
using qp_2err_out = uint32_t[MLX5_ST_SZ_DW(qp_2err_out)];

using qp_2rst_in = uint32_t[MLX5_ST_SZ_DW(qp_2rst_in)];
using qp_2rst_out = uint32_t[MLX5_ST_SZ_DW(qp_2rst_out)];

using query_qp_in = uint32_t[MLX5_ST_SZ_DW(query_qp_in)];
using query_qp_out = uint32_t[MLX5_ST_SZ_DW(query_qp_out)];

int rst2init_requested_attr[DOCA_VERBS_QP_TYPE_RC + 1] = {
    /* [DOCA_VERBS_QP_TYPE_RC] */
    QP_ATTR(PKEY_INDEX) | QP_ATTR(PORT_NUM) | QP_ATTR(ALLOW_REMOTE_WRITE) |
        QP_ATTR(ALLOW_REMOTE_READ),
};

int init2rtr_requested_attr[DOCA_VERBS_QP_TYPE_RC + 1] = {
    /* [DOCA_VERBS_QP_TYPE_RC] */
    QP_ATTR(RQ_PSN) | QP_ATTR(DEST_QP_NUM) | QP_ATTR(PATH_MTU) | QP_ATTR(AH_ATTR) |
        QP_ATTR(MIN_RNR_TIMER),
};

int rtr2rts_requested_attr[DOCA_VERBS_QP_TYPE_RC + 1] = {
    /* [DOCA_VERBS_QP_TYPE_RC] */
    QP_ATTR(SQ_PSN) | QP_ATTR(ACK_TIMEOUT) | QP_ATTR(RETRY_CNT) | QP_ATTR(RNR_RETRY),
};

int init2init_optional_attr[DOCA_VERBS_QP_TYPE_RC + 1] = {
    /* [DOCA_VERBS_QP_TYPE_RC] */
    QP_ATTR(CURRENT_STATE) | QP_ATTR(NEXT_STATE) | QP_ATTR(PKEY_INDEX) | QP_ATTR(PORT_NUM) |
        QP_ATTR(ALLOW_REMOTE_WRITE) | QP_ATTR(ALLOW_REMOTE_READ) | QP_ATTR(ATOMIC_MODE) |
        QP_ATTR(LAG_TX_PORT_AFFINITY),
};

int init2rtr_optional_attr[DOCA_VERBS_QP_TYPE_RC + 1] = {
    /* [DOCA_VERBS_QP_TYPE_RC] */
    QP_ATTR(CURRENT_STATE) | QP_ATTR(NEXT_STATE) | QP_ATTR(PKEY_INDEX) |
        QP_ATTR(ALLOW_REMOTE_WRITE) | QP_ATTR(ALLOW_REMOTE_READ) | QP_ATTR(ATOMIC_MODE) |
        QP_ATTR(MAX_DEST_RD_ATOMIC) | QP_ATTR(LAG_TX_PORT_AFFINITY),
};

int rtr2rts_optional_attr[DOCA_VERBS_QP_TYPE_RC + 1] = {
    /* [DOCA_VERBS_QP_TYPE_RC] */
    QP_ATTR(CURRENT_STATE) | QP_ATTR(NEXT_STATE) | QP_ATTR(MIN_RNR_TIMER) |
        QP_ATTR(ALLOW_REMOTE_WRITE) | QP_ATTR(ATOMIC_MODE) | QP_ATTR(MAX_QP_RD_ATOMIC),
};

int rts2rts_optional_attr[DOCA_VERBS_QP_TYPE_RC + 1] = {
    /* [DOCA_VERBS_QP_TYPE_RC] */
    QP_ATTR(CURRENT_STATE) | QP_ATTR(NEXT_STATE) | QP_ATTR(ALLOW_REMOTE_WRITE) |
        QP_ATTR(ALLOW_REMOTE_READ) | QP_ATTR(ATOMIC_MODE) | QP_ATTR(MIN_RNR_TIMER) |
        QP_ATTR(AH_ATTR) | QP_ATTR(LAG_TX_PORT_AFFINITY),
};

const char *qp_attr_to_string(int attr) {
    switch (attr) {
        case DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE:
            return "ALLOW_REMOTE_WRITE";
        case DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ:
            return "ALLOW_REMOTE_READ";
        case DOCA_VERBS_QP_ATTR_PKEY_INDEX:
            return "PKEY_INDEX";
        case DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER:
            return "MIN_RNR_TIMER";
        case DOCA_VERBS_QP_ATTR_PORT_NUM:
            return "PORT_NUM";
        case DOCA_VERBS_QP_ATTR_NEXT_STATE:
            return "NEXT_STATE";
        case DOCA_VERBS_QP_ATTR_CURRENT_STATE:
            return "CURRENT_STATE";
        case DOCA_VERBS_QP_ATTR_PATH_MTU:
            return "PATH_MTU";
        case DOCA_VERBS_QP_ATTR_RQ_PSN:
            return "RQ_PSN";
        case DOCA_VERBS_QP_ATTR_SQ_PSN:
            return "SQ_PSN";
        case DOCA_VERBS_QP_ATTR_DEST_QP_NUM:
            return "DEST_QP_NUM";
        case DOCA_VERBS_QP_ATTR_ACK_TIMEOUT:
            return "ACK_TIMEOUT";
        case DOCA_VERBS_QP_ATTR_RETRY_CNT:
            return "RETRY_CNT";
        case DOCA_VERBS_QP_ATTR_RNR_RETRY:
            return "RNR_RETRY";
        case DOCA_VERBS_QP_ATTR_AH_ATTR:
            return "AH_ATTR";
        case DOCA_VERBS_QP_ATTR_ATOMIC_MODE:
            return "ATOMIC_MODE";
        case DOCA_VERBS_QP_ATTR_MAX_QP_RD_ATOMIC:
            return "MAX_QP_RD_ATOMIC";
        case DOCA_VERBS_QP_ATTR_MAX_DEST_RD_ATOMIC:
            return "MAX_DEST_RD_ATOMIC";
        case DOCA_VERBS_QP_ATTR_LAG_TX_PORT_AFFINITY:
            return "LAG_TX_PORT_AFFINITY";
        default:
            break;
    }

    return "UNKNOWN";
}

void print_if_missing_attr(int required_attr_mask, int attr_mask, int attr_to_check) {
    if ((required_attr_mask & attr_to_check) != 0 && (attr_mask & attr_to_check) == 0)
        DOCA_LOG(LOG_ERR, "%s is required but diabled in attr_mask (%d)",
                 qp_attr_to_string(attr_to_check), attr_mask);
}

void print_missing_attrs(int required_attr_mask, int attr_mask) {
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_MAX_QP_RD_ATOMIC);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_MAX_DEST_RD_ATOMIC);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_PKEY_INDEX);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_PORT_NUM);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_NEXT_STATE);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_CURRENT_STATE);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_PATH_MTU);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_RQ_PSN);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_SQ_PSN);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_DEST_QP_NUM);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_ACK_TIMEOUT);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_RETRY_CNT);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_RNR_RETRY);
    print_if_missing_attr(required_attr_mask, attr_mask, DOCA_VERBS_QP_ATTR_AH_ATTR);
}

static doca_error_t is_lag_tx_port_affinity_attr_valid(
    uint8_t lag_tx_port_affinity, struct doca_verbs_device_attr *verbs_device_attr,
    doca_verbs_qp_state_mod state_mod) {
    if (lag_tx_port_affinity > 0) {
        if (verbs_device_attr->m_is_lag_tx_port_affinity_supported == 0) {
            DOCA_LOG(LOG_ERR, "lag_tx_port_affinity is not supported by the device");
            return DOCA_ERROR_NOT_SUPPORTED;
        }

        if ((state_mod == DOCA_VERBS_QP_INIT2INIT || state_mod == DOCA_VERBS_QP_INIT2RTR) &&
            (!verbs_device_attr->m_is_init2_lag_tx_port_affinity_supported)) {
            DOCA_LOG(LOG_ERR,
                     "lag_tx_port_affinity is not supported in INIT2INIT or INIT2RTR state");
            return DOCA_ERROR_NOT_SUPPORTED;
        }

        if ((state_mod == DOCA_VERBS_QP_RTS2RTS) &&
            (!verbs_device_attr->m_is_rts2rts_lag_tx_port_affinity_supported)) {
            DOCA_LOG(LOG_ERR, "lag_tx_port_affinity is not supported in RTS2RTS state");
            return DOCA_ERROR_NOT_SUPPORTED;
        }
    }

    if (lag_tx_port_affinity > verbs_device_attr->m_num_lag_ports) {
        DOCA_LOG(LOG_ERR, "The specified lag_tx_port_affinity is out of range");
        return DOCA_ERROR_INVALID_VALUE;
    }

    return DOCA_SUCCESS;
}

bool is_X2rst_attrs_valid(int attr_mask) {
    int valid_attr = (DOCA_VERBS_QP_ATTR_CURRENT_STATE | DOCA_VERBS_QP_ATTR_NEXT_STATE);

    if (attr_mask & ~(valid_attr)) {
        DOCA_LOG(LOG_ERR, "attr_mask contains invalid bit attr_masks (attr_mask=%d)", attr_mask);
        return false;
    }

    return true;
}

bool is_X2err_attrs_valid(int attr_mask) {
    int valid_attr = (DOCA_VERBS_QP_ATTR_CURRENT_STATE | DOCA_VERBS_QP_ATTR_NEXT_STATE);

    if (attr_mask & ~(valid_attr)) {
        DOCA_LOG(LOG_ERR, "attr_mask contains invalid bit attr_masks (attr_mask=%d)", attr_mask);
        return false;
    }

    return true;
}

bool is_rst2init_attrs_valid(int attr_mask, uint32_t qp_type) {
    int required_attr = rst2init_requested_attr[qp_type];
    int valid_attr = required_attr | DOCA_VERBS_QP_ATTR_CURRENT_STATE |
                     DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_ATOMIC_MODE |
                     DOCA_VERBS_QP_ATTR_LAG_TX_PORT_AFFINITY;

    if (attr_mask & ~(valid_attr)) {
        DOCA_LOG(LOG_ERR, "attr_mask contains invalid bit attr_masks (attr_mask=%d)", attr_mask);
        return false;
    }

    if ((required_attr & attr_mask) != required_attr) {
        print_missing_attrs(required_attr, attr_mask);
        return false;
    }

    return true;
}

bool is_init2init_attrs_valid(int attr_mask, uint32_t qp_type) {
    int valid_attr = init2init_optional_attr[qp_type];

    if (attr_mask & ~(valid_attr)) {
        DOCA_LOG(LOG_ERR, "attr_mask contains invalid bit attr_masks (attr_mask=%d)", attr_mask);
        return false;
    }

    return true;
}

bool is_init2rtr_attrs_valid(int attr_mask, uint32_t qp_type) {
    int required_attr = init2rtr_requested_attr[qp_type];
    int valid_attr = required_attr | init2rtr_optional_attr[qp_type];

    if (attr_mask & ~(valid_attr)) {
        DOCA_LOG(LOG_ERR, "attr_mask contains invalid bit attr_masks (attr_mask=%d)", attr_mask);
        return false;
    }

    if ((required_attr & attr_mask) != required_attr) {
        print_missing_attrs(required_attr, attr_mask);
        return false;
    }

    return true;
}

bool is_rtr2rts_attrs_valid(int attr_mask, uint32_t qp_type) {
    int required_attr = rtr2rts_requested_attr[qp_type];
    int valid_attr = required_attr | rtr2rts_optional_attr[qp_type];

    if (attr_mask & ~(valid_attr)) {
        DOCA_LOG(LOG_ERR, "attr_mask contains invalid bit attr_masks (attr_mask=%d)", attr_mask);
        return false;
    }

    if ((required_attr & attr_mask) != required_attr) {
        print_missing_attrs(required_attr, attr_mask);
        return false;
    }

    return true;
}

bool is_rts2rts_attrs_valid(int attr_mask, uint32_t qp_type) {
    int valid_attr = rts2rts_optional_attr[qp_type];

    if (attr_mask & ~(valid_attr)) {
        DOCA_LOG(LOG_ERR, "attr_mask contains invalid bit attr_masks (attr_mask=%d)", attr_mask);
        return false;
    }

    return true;
}

void convert_doca_verbs_qp_attr_mask_to_legal_mlx5_qp_opt_param_mask(
    int attr_mask, int &mlx5_opt_mask, doca_verbs_qp_state_mod state_mod) {
    mlx5_opt_mask = 0;

    static const int valid_opt_mask[] = {
        // RST2INIT
        0,
        // INIT2INIT
        DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ |
            DOCA_VERBS_QP_ATTR_ATOMIC_MODE | DOCA_VERBS_QP_ATTR_PKEY_INDEX |
            DOCA_VERBS_QP_ATTR_PORT_NUM | DOCA_VERBS_QP_ATTR_LAG_TX_PORT_AFFINITY,
        // INIT2RTR
        DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ |
            DOCA_VERBS_QP_ATTR_ATOMIC_MODE | DOCA_VERBS_QP_ATTR_PKEY_INDEX |
            DOCA_VERBS_QP_ATTR_LAG_TX_PORT_AFFINITY,
        // RTR2RTS
        DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE | DOCA_VERBS_QP_ATTR_ATOMIC_MODE |
            DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER,
        // RTS2RTS
        DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ |
            DOCA_VERBS_QP_ATTR_ATOMIC_MODE | DOCA_VERBS_QP_ATTR_AH_ATTR |
            DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER | DOCA_VERBS_QP_ATTR_LAG_TX_PORT_AFFINITY,
    };

    attr_mask &= valid_opt_mask[state_mod];

    if (attr_mask & DOCA_VERBS_QP_ATTR_PKEY_INDEX)
        mlx5_opt_mask |= PRIV_DOCA_MLX5_QP_OPT_PARAM_PKEY_INDEX;

    if (attr_mask & DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER)
        mlx5_opt_mask |= PRIV_DOCA_MLX5_QP_OPT_PARAM_MIN_RNR_NAK;

    if (attr_mask & DOCA_VERBS_QP_ATTR_PORT_NUM)
        mlx5_opt_mask |= PRIV_DOCA_MLX5_QP_OPT_PARAM_PORT_NUM;

    if (attr_mask & DOCA_VERBS_QP_ATTR_AH_ATTR)
        mlx5_opt_mask |= (PRIV_DOCA_MLX5_QP_OPT_SGID_INDEX | PRIV_DOCA_MLX5_QP_OPT_DSCP);

    if (attr_mask & DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE) {
        mlx5_opt_mask |= PRIV_DOCA_MLX5_QP_OPT_PARAM_RWE;
    }

    if (attr_mask & DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ) {
        mlx5_opt_mask |= PRIV_DOCA_MLX5_QP_OPT_PARAM_RRE;
    }

    if (attr_mask & DOCA_VERBS_QP_ATTR_ATOMIC_MODE) {
        mlx5_opt_mask |= PRIV_DOCA_MLX5_QP_OPT_PARAM_RAE;
    }

    if (attr_mask & DOCA_VERBS_QP_ATTR_LAG_TX_PORT_AFFINITY) {
        mlx5_opt_mask |= PRIV_DOCA_MLX5_QP_OPT_PARAM_LAG_TX_PORT_AFFINITY;
    }
}

doca_error_t query_roce_version(struct ibv_context *ctx, uint8_t sgid_index,
                                uint8_t &roce_version) noexcept {
    uint32_t in[MLX5_ST_SZ_DW(query_roce_address_in)] = {0};
    constexpr auto out_size =
        MLX5_ST_SZ_DW(query_roce_address_out) + MLX5_ST_SZ_DW(roce_addr_layout);
    uint32_t out[out_size] = {0};

    DEVX_SET(query_roce_address_in, &in, opcode, MLX5_CMD_OP_QUERY_ROCE_ADDRESS);
    DEVX_SET(query_roce_address_in, &in, roce_address_index, sgid_index);

    auto ret = doca_verbs_wrapper_mlx5dv_devx_general_cmd(ctx, in, sizeof(in), out, sizeof(out));
    if (ret != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to query roce version");
        return DOCA_ERROR_DRIVER;
    }

    roce_version = DEVX_GET(query_roce_address_out, out, roce_address[0].roce_version);

    DOCA_LOG(LOG_INFO, "roce_version = %d", roce_version);

    return DOCA_SUCCESS;
}

doca_error_t convert_doca_mtu_size_to_prm_mtu_size(doca_verbs_mtu_size mtu_size,
                                                   uint32_t &prm_mtu_size) noexcept {
    switch (mtu_size) {
        case DOCA_VERBS_MTU_SIZE_256_BYTES:
            prm_mtu_size = MLX5_QPC_MTU_256_BYTES;
            break;
        case DOCA_VERBS_MTU_SIZE_512_BYTES:
            prm_mtu_size = MLX5_QPC_MTU_512_BYTES;
            break;
        case DOCA_VERBS_MTU_SIZE_1K_BYTES:
            prm_mtu_size = MLX5_QPC_MTU_1K_BYTES;
            break;
        case DOCA_VERBS_MTU_SIZE_2K_BYTES:
            prm_mtu_size = MLX5_QPC_MTU_2K_BYTES;
            break;
        case DOCA_VERBS_MTU_SIZE_4K_BYTES:
            prm_mtu_size = MLX5_QPC_MTU_4K_BYTES;
            break;
        case DOCA_VERBS_MTU_SIZE_RAW_ETHERNET:
            prm_mtu_size = MLX5_QPC_MTU_RAW_ETHERNET_QP;
            break;
        default:
            DOCA_LOG(LOG_ERR, "Can't convert invalid DOCA mtu size=%d", mtu_size);
            return DOCA_ERROR_INVALID_VALUE;
    }

    return DOCA_SUCCESS;
}

doca_error_t convert_prm_mtu_size_to_doca_verbs_mtu_size(uint32_t prm_mtu_size,
                                                         doca_verbs_mtu_size &mtu_size) noexcept {
    switch (prm_mtu_size) {
        case MLX5_QPC_MTU_256_BYTES:
            mtu_size = DOCA_VERBS_MTU_SIZE_256_BYTES;
            break;
        case MLX5_QPC_MTU_512_BYTES:
            mtu_size = DOCA_VERBS_MTU_SIZE_512_BYTES;
            break;
        case MLX5_QPC_MTU_1K_BYTES:
            mtu_size = DOCA_VERBS_MTU_SIZE_1K_BYTES;
            break;
        case MLX5_QPC_MTU_2K_BYTES:
            mtu_size = DOCA_VERBS_MTU_SIZE_2K_BYTES;
            break;
        case MLX5_QPC_MTU_4K_BYTES:
            mtu_size = DOCA_VERBS_MTU_SIZE_4K_BYTES;
            break;
        case MLX5_QPC_MTU_RAW_ETHERNET_QP:
            mtu_size = DOCA_VERBS_MTU_SIZE_RAW_ETHERNET;
            break;
        default:
            DOCA_LOG(LOG_ERR, "Can't convert invalid prm mtu size=%d", mtu_size);
            return DOCA_ERROR_INVALID_VALUE;
    }

    return DOCA_SUCCESS;
}

int random_in_range(int min, int max)
{
    /* Thread-local generator seeded once per thread. The previous code called
     * srand(time(NULL)) in init2rtr for every QP, so all QPs opened within the
     * same second drew the same udp_sport (RoCEv2 L4 entropy collapse) and the
     * host application's global C PRNG state was clobbered on every call. */
    thread_local std::mt19937 gen([] {
        std::random_device rd;
        std::seed_seq seq{rd(), rd(), rd(), rd(),
                          static_cast<unsigned>(getpid()),
                          static_cast<unsigned>(
                              std::chrono::steady_clock::now().time_since_epoch().count())};
        return std::mt19937(seq);
    }());
    std::uniform_int_distribution<int> dist(min, max);
    return dist(gen);
}

doca_error_t resolve_remote_mac(ibv_pd *pd_handle, uint8_t local_port_num, uint32_t local_gid_index,
                                uint8_t remote_gid[PRIV_DOCA_GID_BYTE_LENGTH], uint8_t hop_limit,
                                uint8_t is_global,
                                uint8_t mac[PRIV_DOCA_MAC_BYTE_LENGTH]) noexcept {
    struct ibv_ah_attr attr = {};

    attr.port_num = local_port_num;
    attr.grh.sgid_index = local_gid_index;
    memcpy(attr.grh.dgid.raw, remote_gid, PRIV_DOCA_GID_BYTE_LENGTH);
    attr.grh.hop_limit = hop_limit;
    attr.is_global = is_global;

    struct ibv_ah *ah;
    auto ah_ret = doca_verbs_wrapper_ibv_create_ah(pd_handle, &attr, &ah);
    if (ah_ret != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to create ibv_ah. ret=%d", ah_ret);
        return ah_ret;
    }

    struct mlx5dv_obj dv_obj {};
    struct mlx5dv_ah dv_ah {};

    dv_obj.ah.in = ah;
    dv_obj.ah.out = &dv_ah;

    auto ret = doca_verbs_wrapper_mlx5dv_init_obj(&dv_obj, MLX5DV_OBJ_AH);
    if (ret != DOCA_SUCCESS) {
        auto destroy_ret = doca_verbs_wrapper_ibv_destroy_ah(ah);
        if (destroy_ret != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to destroy ibv_ah. ret=%d", destroy_ret);
        }
        DOCA_LOG(LOG_ERR, "Failed to initialize mlx5dv_ah from ibv_ah. ret=%d", ret);
        return DOCA_ERROR_DRIVER;
    }

    // Check needed for coverity
    if (dv_ah.av == nullptr) {
        auto destroy_ret = doca_verbs_wrapper_ibv_destroy_ah(ah);
        if (destroy_ret != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to destroy ibv_ah. ret=%d", destroy_ret);
        }
        DOCA_LOG(LOG_ERR, "Failed to initialize mlx5dv_ah from ibv_ah mlx5dv_ah::av is NULL");
        return DOCA_ERROR_DRIVER;
    }

    memcpy(mac, dv_ah.av->rmac, PRIV_DOCA_MAC_BYTE_LENGTH);

    auto destroy_ah_status = doca_verbs_wrapper_ibv_destroy_ah(ah);
    if (destroy_ah_status != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to destroy ibv_ah. ret=%d", destroy_ah_status);
        return destroy_ah_status;
    }

    return DOCA_SUCCESS;
}

doca_error_t convert_prm_qp_state_to_doca_verbs_qp_state(uint32_t qp_state,
                                                         doca_verbs_qp_state &state) {
    switch (qp_state) {
        case MLX5_QPC_STATE_RST:
            state = DOCA_VERBS_QP_STATE_RST;
            break;
        case MLX5_QPC_STATE_INIT:
            state = DOCA_VERBS_QP_STATE_INIT;
            break;
        case MLX5_QPC_STATE_RTR:
            state = DOCA_VERBS_QP_STATE_RTR;
            break;
        case MLX5_QPC_STATE_RTS:
            state = DOCA_VERBS_QP_STATE_RTS;
            break;
        case MLX5_QPC_STATE_ERR:
            state = DOCA_VERBS_QP_STATE_ERR;
            break;
        default:
            DOCA_LOG(LOG_ERR, "Can't convert invalid prm qp state=%d", qp_state);
            return DOCA_ERROR_INVALID_VALUE;
    }

    return DOCA_SUCCESS;
}

} /* namespace */

/**********************************************************************************************************************
 * doca_verbs Member Functions
 *********************************************************************************************************************/

bool doca_verbs_qp_open::is_qp_attr_state_valid(enum doca_verbs_qp_state state) noexcept {
    switch (state) {
        case DOCA_VERBS_QP_STATE_RST:
        case DOCA_VERBS_QP_STATE_INIT:
        case DOCA_VERBS_QP_STATE_RTR:
        case DOCA_VERBS_QP_STATE_RTS:
        case DOCA_VERBS_QP_STATE_ERR:
            return true;
        default:
            DOCA_LOG(LOG_ERR, "state is invalid (value is %u)", state);
            return false;
    }

    // Shouldn't reach this
    return true;
}

bool doca_verbs_qp_open::is_qp_attr_path_mtu_valid(enum doca_verbs_mtu_size path_mtu) noexcept {
    switch (path_mtu) {
        case DOCA_VERBS_MTU_SIZE_256_BYTES:
        case DOCA_VERBS_MTU_SIZE_512_BYTES:
        case DOCA_VERBS_MTU_SIZE_1K_BYTES:
        case DOCA_VERBS_MTU_SIZE_2K_BYTES:
        case DOCA_VERBS_MTU_SIZE_4K_BYTES:
            return true;
        default:
            DOCA_LOG(LOG_ERR, "path_mtu is invalid (value is %u)", path_mtu);
            return false;
    }

    // Shouldn't reach this
    return true;
}

// No value of PSN causes a value (we print a warning and mask it in case of overflow)
uint32_t doca_verbs_qp_open::is_qp_attr_queue_psn_valid(uint32_t psn) noexcept {
    if (psn & ~0xffffff) {
        DOCA_LOG(LOG_ERR, "PSN value overflow (max is %x). Masking to 24 bits", 0xffffff);
        psn &= 0xffffff;
    }

    return psn;
}

bool doca_verbs_qp_open::is_qp_attr_ah_add_type_valid(
    enum doca_verbs_addr_type addr_type) noexcept {
    switch (addr_type) {
        case DOCA_VERBS_ADDR_TYPE_IPv4:
        case DOCA_VERBS_ADDR_TYPE_IPv6:
        case DOCA_VERBS_ADDR_TYPE_IB_GRH:
        case DOCA_VERBS_ADDR_TYPE_IB_NO_GRH:
            return true;
        default:
            DOCA_LOG(LOG_ERR, "addr_type is invalid (value is %u)", addr_type);
            return false;
    }

    // Shouldn't reach this
    return true;
}

bool doca_verbs_qp_open::is_qp_attr_ah_sgid_index_valid(uint8_t sgid_index) noexcept {
    if (sgid_index >= m_verbs_device_attr->m_gid_table_size) {
        DOCA_LOG(LOG_ERR, "sgid_index should be less than %u (value is %u)",
                 m_verbs_device_attr->m_gid_table_size - 1, sgid_index);
        return false;
    }

    return true;
}

bool doca_verbs_qp_open::is_qp_attr_pkey_index_valid(uint16_t pkey_index) noexcept {
    if (pkey_index > m_verbs_device_attr->m_max_pkeys) {
        DOCA_LOG(LOG_ERR, "pkey_index should be less than %u (value is %u)",
                 m_verbs_device_attr->m_max_pkeys, pkey_index);
        return false;
    }

    return true;
}

bool doca_verbs_qp_open::is_qp_attr_port_num_valid(uint16_t port_num) noexcept {
    if (port_num > m_verbs_device_attr->m_phys_port_cnt || port_num < 1) {
        DOCA_LOG(LOG_ERR, "port_num should be from %u to %u (value is %u)", 1,
                 m_verbs_device_attr->m_phys_port_cnt, port_num);
        return false;
    }

    return true;
}

bool doca_verbs_qp_open::is_qp_attr_valid(struct doca_verbs_qp_attr_open *verbs_qp_attr,
                                          int attr_mask) noexcept {
    if ((attr_mask & DOCA_VERBS_QP_ATTR_CURRENT_STATE) &&
        !is_qp_attr_state_valid(verbs_qp_attr->current_state))
        return false;
    if ((attr_mask & DOCA_VERBS_QP_ATTR_NEXT_STATE) &&
        !is_qp_attr_state_valid(verbs_qp_attr->next_state))
        return false;
    if ((attr_mask & DOCA_VERBS_QP_ATTR_PATH_MTU) &&
        !is_qp_attr_path_mtu_valid(verbs_qp_attr->path_mtu))
        return false;
    if ((attr_mask & DOCA_VERBS_QP_ATTR_RQ_PSN))
        verbs_qp_attr->rq_psn = is_qp_attr_queue_psn_valid(verbs_qp_attr->rq_psn);
    if ((attr_mask & DOCA_VERBS_QP_ATTR_SQ_PSN))
        verbs_qp_attr->sq_psn = is_qp_attr_queue_psn_valid(verbs_qp_attr->sq_psn);
    if ((attr_mask & DOCA_VERBS_QP_ATTR_AH_ATTR) &&
        !is_qp_attr_ah_add_type_valid(verbs_qp_attr->ah_attr.addr_type))
        return false;
    if ((attr_mask & DOCA_VERBS_QP_ATTR_AH_ATTR) &&
        !is_qp_attr_ah_sgid_index_valid(verbs_qp_attr->ah_attr.sgid_index))
        return false;
    if ((attr_mask & DOCA_VERBS_QP_ATTR_PKEY_INDEX) &&
        !is_qp_attr_pkey_index_valid(verbs_qp_attr->pkey_index))
        return false;
    if ((attr_mask & DOCA_VERBS_QP_ATTR_PORT_NUM) &&
        !is_qp_attr_port_num_valid(verbs_qp_attr->port_num))
        return false;

    return true;
}

doca_verbs_qp_state doca_verbs_qp_open::get_current_state() const noexcept {
    return m_current_state;
}

doca_error_t doca_verbs_qp_open::create_qp_obj(
    uint32_t uar_id, uint32_t log_rq_size, uint32_t log_sq_size_wqebb, uint32_t log_stride,
    uint64_t dbr_umem_offset, uint32_t dbr_umem_id, uint64_t wq_umem_offset, uint32_t wq_umem_id,
    struct doca_verbs_qp_init_attr_open *verbs_qp_init_attr) noexcept {
    create_qp_in create_in{0};
    create_qp_out create_out{0};

    if (verbs_qp_init_attr->send_cq) {
        if (verbs_qp_init_attr->send_cq->type != DOCA_VERBS_SDK_LIB_TYPE_OPEN) {
            DOCA_LOG(LOG_ERR, "Error: send_cq is not an open handler");
            return DOCA_ERROR_NOT_SUPPORTED;
        }
    }

    if (verbs_qp_init_attr->receive_cq) {
        if (verbs_qp_init_attr->receive_cq->type != DOCA_VERBS_SDK_LIB_TYPE_OPEN) {
            DOCA_LOG(LOG_ERR, "Error: receive_cq is not an open handler");
            return DOCA_ERROR_NOT_SUPPORTED;
        }
    }

    void *qpc = MLX5_ADDR_OF(create_qp_in, create_in, qpc);

    const bool use_rq = ((m_rq_size > 0) || (verbs_qp_init_attr->srq != nullptr));

    DEVX_SET(create_qp_in, create_in, opcode, MLX5_CMD_OP_CREATE_QP);
    DEVX_SET(qpc, qpc, st, MLX5_QPC_ST_RC);

    struct mlx5dv_pd dvpd;
    struct mlx5dv_obj dv_obj;
    // Query pdn
    memset(&dv_obj, 0, sizeof(dv_obj));
    dv_obj.pd.in = m_pd;
    dv_obj.pd.out = &dvpd;

    auto ret = doca_verbs_wrapper_mlx5dv_init_obj(&dv_obj, MLX5DV_OBJ_PD);
    if (ret != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Error in mlx5dv PD initialization");
        return DOCA_ERROR_DRIVER;
    }

    DEVX_SET(qpc, qpc, pd, dvpd.pdn);

    DEVX_SET(qpc, qpc, user_index, verbs_qp_init_attr->user_index);
    DEVX_SET(qpc, qpc, uar_page, uar_id);

    if (m_sq_size_wqebb > 0) {
        if (verbs_qp_init_attr->send_cq == nullptr) {
            DOCA_LOG(LOG_ERR, "Failed to create QP. Send CQ is null");
            return DOCA_ERROR_INVALID_VALUE;
        }
        DEVX_SET(qpc, qpc, cqn_snd, verbs_qp_init_attr->send_cq->open->get_cqn());
        DEVX_SET(qpc, qpc, log_sq_size, log_sq_size_wqebb);
    } else {
        DEVX_SET(qpc, qpc, no_sq, 1);
    }

    if (use_rq) {
        if (verbs_qp_init_attr->receive_cq == nullptr) {
            DOCA_LOG(LOG_ERR, "Failed to create QP. Receive CQ is null");
            return DOCA_ERROR_INVALID_VALUE;
        }

        DEVX_SET(qpc, qpc, cqn_rcv, verbs_qp_init_attr->receive_cq->open->get_cqn());

        if (verbs_qp_init_attr->srq != nullptr) {
            /* Case of SRQ */
            DEVX_SET(qpc, qpc, srqn_rmpn_xrqn, verbs_qp_init_attr->srq->get_srqn());
            DEVX_SET(qpc, qpc, rq_type, MLX5_QPC_RQ_TYPE_SRQ_RMP_XRC_SRQ_XRQ);
            m_srq = verbs_qp_init_attr->srq;
        } else if (m_rq_size > 0) {
            /* Case of regular RQ */
            DEVX_SET(qpc, qpc, log_rq_stride, log_stride);
            DEVX_SET(qpc, qpc, log_rq_size, log_rq_size);
            DEVX_SET(qpc, qpc, rq_type, MLX5_QPC_RQ_TYPE_REGULAR);
        }
    } else {
        /* Case of no RQ */
        DEVX_SET(qpc, qpc, rq_type, MLX5_QPC_RQ_TYPE_ZERO_SIZE_RQ);
    }

    // DEVX_SET(qpc, qpc, cs_req, 0);            // Disable CS Request
    // DEVX_SET(qpc, qpc, cs_res, 0);            // Disable CS Response

    DEVX_SET(qpc, qpc, send_dbr_mode, verbs_qp_init_attr->send_dbr_mode);
    DEVX_SET(qpc, qpc, dbr_umem_valid, 1);
    DEVX_SET(qpc, qpc, dbr_umem_id, dbr_umem_id);
    DEVX_SET64(qpc, qpc, dbr_addr, dbr_umem_offset);

    DEVX_SET(qpc, qpc, cd_master, verbs_qp_init_attr->core_direct_master);

    DEVX_SET64(create_qp_in, create_in, wq_umem_offset, wq_umem_offset);
    DEVX_SET(create_qp_in, create_in, wq_umem_id, wq_umem_id);
    DEVX_SET(create_qp_in, create_in, wq_umem_valid, 1);

    /* Since wq_umem_valid == 1, FW deduces page size from umem and this field is reserved */
    DEVX_SET(qpc, qpc, log_page_size, 0);

    /* Create DevX object */
    auto status = doca_verbs_wrapper_mlx5dv_devx_obj_create(
        m_ibv_ctx, create_in, sizeof(create_in), create_out, sizeof(create_out), &m_qp_obj);
    if (status != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to create QP. DevX error, syndrome=0x%x",
                 DEVX_GET(nop_out, create_out, syndrome));
        return status;
    }

    m_qp_num = DEVX_GET(create_qp_out, create_out, qpn);
    m_current_state = DOCA_VERBS_QP_STATE_RST;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_open::rst2init(struct doca_verbs_qp_attr_open *verbs_qp_attr,
                                          int attr_mask) noexcept {
    rst2init_qp_in in{0};
    rst2init_qp_out out{0};

    if (!is_rst2init_attrs_valid(attr_mask, m_qp_type)) {
        DOCA_LOG(LOG_ERR, "rst2init attrs are invalid");
        return DOCA_ERROR_INVALID_VALUE;
    }

    void *qpc = MLX5_ADDR_OF(rst2init_qp_in, &in, qpc);
    DEVX_SET(rst2init_qp_in, &in, opcode, MLX5_CMD_OP_RST2INIT_QP);
    DEVX_SET(rst2init_qp_in, &in, qpn, m_qp_num);
    DEVX_SET(qpc, qpc, primary_address_path.vhca_port_num, verbs_qp_attr->port_num);
    DEVX_SET(qpc, qpc, pm_state, MLX5_QPC_PM_STATE_MIGRATED);
    DEVX_SET(qpc, qpc, counter_set_id, verbs_qp_attr->counter_set_id);
    DEVX_SET(qpc, qpc, primary_address_path.pkey_index, verbs_qp_attr->pkey_index);

    if (verbs_qp_attr->allow_remote_write == 1) {
        DEVX_SET(qpc, qpc, rwe, 1);
    }

    if ((attr_mask & DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ) &&
        verbs_qp_attr->allow_remote_read == 1) {
        DEVX_SET(qpc, qpc, rre, 1);
    }

    if (verbs_qp_attr->allow_remote_write == 1) {
        DEVX_SET(qpc, qpc, rwe, 1);
    }

    if ((attr_mask & DOCA_VERBS_QP_ATTR_ATOMIC_MODE) &&
        (verbs_qp_attr->atomic_mode != DOCA_VERBS_QP_ATOMIC_MODE_NONE)) {
        DEVX_SET(qpc, qpc, rae, 1);
        DEVX_SET(qpc, qpc, atomic_mode, verbs_qp_attr->atomic_mode);
    }

    if ((attr_mask & DOCA_VERBS_QP_ATTR_LAG_TX_PORT_AFFINITY)) {
        doca_error_t status = is_lag_tx_port_affinity_attr_valid(
            verbs_qp_attr->lag_tx_port_affinity, m_verbs_device_attr, DOCA_VERBS_QP_RST2INIT);
        if (status != DOCA_SUCCESS) {
            return status;
        }

        DEVX_SET(qpc, qpc, lag_tx_port_affinity, verbs_qp_attr->lag_tx_port_affinity);
    }

    auto ret =
        doca_verbs_wrapper_mlx5dv_devx_obj_modify(m_qp_obj, in, sizeof(in), out, sizeof(out));
    if (ret != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to modify QP rst2init");
        return ret;
    }

    m_current_state = DOCA_VERBS_QP_STATE_INIT;

    DOCA_LOG(LOG_INFO, "DOCA IB Verbs QP %p: has been successfully moved to Init state", this);

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_open::init2init(struct doca_verbs_qp_attr_open *verbs_qp_attr,
                                           int attr_mask) noexcept {
    init2init_qp_in in{0};
    init2init_qp_out out{0};

    if (!is_init2init_attrs_valid(attr_mask, m_qp_type)) {
        DOCA_LOG(LOG_ERR, "init2init attrs are invalid");
        return DOCA_ERROR_INVALID_VALUE;
    }

    void *qpc = MLX5_ADDR_OF(init2init_qp_in, &in, qpc);
    DEVX_SET(init2init_qp_in, &in, opcode, MLX5_CMD_OP_INIT2INIT_QP);
    DEVX_SET(init2init_qp_in, &in, qpn, m_qp_num);
    DEVX_SET(qpc, qpc, primary_address_path.vhca_port_num, verbs_qp_attr->port_num);
    DEVX_SET(qpc, qpc, primary_address_path.pkey_index, verbs_qp_attr->pkey_index);

    if (verbs_qp_attr->allow_remote_write == 1) {
        DEVX_SET(qpc, qpc, rwe, 1);
    }

    if ((attr_mask & DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ) &&
        verbs_qp_attr->allow_remote_read == 1) {
        DEVX_SET(qpc, qpc, rre, 1);
    }

    if ((attr_mask & DOCA_VERBS_QP_ATTR_ATOMIC_MODE) &&
        (verbs_qp_attr->atomic_mode != DOCA_VERBS_QP_ATOMIC_MODE_NONE)) {
        DEVX_SET(qpc, qpc, rae, 1);
        DEVX_SET(qpc, qpc, atomic_mode, verbs_qp_attr->atomic_mode);
    }

    if ((attr_mask & DOCA_VERBS_QP_ATTR_LAG_TX_PORT_AFFINITY)) {
        doca_error_t status = is_lag_tx_port_affinity_attr_valid(
            verbs_qp_attr->lag_tx_port_affinity, m_verbs_device_attr, DOCA_VERBS_QP_INIT2INIT);
        if (status != DOCA_SUCCESS) {
            return status;
        }

        DEVX_SET(qpc, qpc, lag_tx_port_affinity, verbs_qp_attr->lag_tx_port_affinity);
    }

    int mlx5_opt_param_mask{0};
    convert_doca_verbs_qp_attr_mask_to_legal_mlx5_qp_opt_param_mask(attr_mask, mlx5_opt_param_mask,
                                                                    DOCA_VERBS_QP_INIT2INIT);
    DEVX_SET(init2init_qp_in, &in, opt_param_mask, mlx5_opt_param_mask);

    auto ret =
        doca_verbs_wrapper_mlx5dv_devx_obj_modify(m_qp_obj, in, sizeof(in), out, sizeof(out));
    if (ret != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to modify QP init2init");
        return ret;
    }

    m_current_state = DOCA_VERBS_QP_STATE_INIT;

    DOCA_LOG(LOG_INFO, "DOCA IB Verbs QP %p: has been successfully moved to Init state", this);

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_open::init2rtr(struct doca_verbs_qp_attr_open *verbs_qp_attr,
                                          int attr_mask) noexcept {
    if (!is_init2rtr_attrs_valid(attr_mask, m_qp_type)) {
        DOCA_LOG(LOG_ERR, "init2rtr attrs are invalid");
        return DOCA_ERROR_INVALID_VALUE;
    }
    if ((attr_mask & DOCA_VERBS_QP_ATTR_AH_ATTR) && !verbs_qp_attr->ah_attr_enabled) {
        DOCA_LOG(LOG_ERR, "AH_ATTR mask is enabled but ah_attr=nullptr");
        return DOCA_ERROR_INVALID_VALUE;
    }

    init2rtr_qp_in in{0};
    init2rtr_qp_out out{0};

    void *qpc = MLX5_ADDR_OF(init2rtr_qp_in, in, qpc);
    DEVX_SET(init2rtr_qp_in, in, opcode, MLX5_CMD_OP_INIT2RTR_QP);
    DEVX_SET(init2rtr_qp_in, in, qpn, m_qp_num);
    DEVX_SET(qpc, qpc, next_rcv_psn, verbs_qp_attr->rq_psn);
    DEVX_SET(qpc, qpc, remote_qpn, verbs_qp_attr->dest_qp_num);
    DEVX_SET(qpc, qpc, log_msg_max, sc_verbs_log_msg_max);

    if (m_init_attr.is_ordering_semantic_set) {
        if (!m_verbs_device_attr->m_dp_ordering_force) {
            DOCA_LOG(LOG_ERR, "DP ordering force capability is not supported by the device");
            return DOCA_ERROR_NOT_SUPPORTED;
        }

        if (m_init_attr.ordering_semantic > m_verbs_device_attr->m_dp_ordering_rc) {
            DOCA_LOG(LOG_ERR, "Requested DP ordering semantic is not supported by the device");
            return DOCA_ERROR_NOT_SUPPORTED;
        }

        DEVX_SET(qpc, qpc, dp_ordering_force, 1);
        switch (m_init_attr.ordering_semantic) {
            case DOCA_VERBS_QP_ORDERING_SEMANTIC_IBTA:
                DEVX_SET(qpc, qpc, dp_ordering_0, PRIV_DOCA_MLX5_DP_ORDERING_IBTA & 0x1);
                DEVX_SET(qpc, qpc, dp_ordering_1, (PRIV_DOCA_MLX5_DP_ORDERING_IBTA & 0x2) >> 1);
                break;
            case DOCA_VERBS_QP_ORDERING_SEMANTIC_OOO_RW:
                DEVX_SET(qpc, qpc, dp_ordering_0, PRIV_DOCA_MLX5_DP_ORDERING_OOO_RW & 0x1);
                DEVX_SET(qpc, qpc, dp_ordering_1, (PRIV_DOCA_MLX5_DP_ORDERING_OOO_RW & 0x2) >> 1);
                break;
            case DOCA_VERBS_QP_ORDERING_SEMANTIC_OOO_ALL:
                DEVX_SET(qpc, qpc, dp_ordering_0, PRIV_DOCA_MLX5_DP_ORDERING_OOO_ALL & 0x1);
                DEVX_SET(qpc, qpc, dp_ordering_1, (PRIV_DOCA_MLX5_DP_ORDERING_OOO_ALL & 0x2) >> 1);
                break;
            default:
                // Shouldn't reach this
                return DOCA_ERROR_UNKNOWN;
        }
    }

    uint32_t prm_mtu{};
    auto status = convert_doca_mtu_size_to_prm_mtu_size(verbs_qp_attr->path_mtu, prm_mtu);
    if (status != DOCA_SUCCESS) return status;
    DEVX_SET(qpc, qpc, mtu, prm_mtu);

    if (attr_mask & DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER)
        DEVX_SET(qpc, qpc, min_rnr_nak, verbs_qp_attr->min_rnr_timer);
    if ((verbs_qp_attr->ah_attr.addr_type == DOCA_VERBS_ADDR_TYPE_IB_GRH) ||
        (verbs_qp_attr->ah_attr.addr_type == DOCA_VERBS_ADDR_TYPE_IB_NO_GRH)) { /* IB */
        DEVX_SET(qpc, qpc, primary_address_path.tclass, verbs_qp_attr->ah_attr.traffic_class);
        DEVX_SET(qpc, qpc, primary_address_path.rlid, verbs_qp_attr->ah_attr.dlid);
        DEVX_SET(qpc, qpc, primary_address_path.sl, verbs_qp_attr->ah_attr.sl);
    }
    DEVX_SET(qpc, qpc, primary_address_path.stat_rate, verbs_qp_attr->ah_attr.static_rate);

    if (verbs_qp_attr->ah_attr.addr_type != DOCA_VERBS_ADDR_TYPE_IB_NO_GRH) {
        memcpy(MLX5_ADDR_OF(qpc, qpc, primary_address_path.rgid_rip),
               verbs_qp_attr->ah_attr.gid.raw, sizeof(struct doca_verbs_gid));
        DEVX_SET(qpc, qpc, primary_address_path.hop_limit, verbs_qp_attr->ah_attr.hop_limit);
        DEVX_SET(qpc, qpc, primary_address_path.src_addr_index, verbs_qp_attr->ah_attr.sgid_index);
    }

    if ((verbs_qp_attr->ah_attr.addr_type == DOCA_VERBS_ADDR_TYPE_IPv4) ||
        (verbs_qp_attr->ah_attr.addr_type == DOCA_VERBS_ADDR_TYPE_IPv6)) { /* ROCE */
        uint8_t dest_mac[PRIV_DOCA_MAC_BYTE_LENGTH];
        status =
            resolve_remote_mac(m_pd, PRIV_DOCA_VERBS_PORT_NUM, verbs_qp_attr->ah_attr.sgid_index,
                               verbs_qp_attr->ah_attr.gid.raw, verbs_qp_attr->ah_attr.hop_limit,
                               verbs_qp_attr->ah_attr.is_global, dest_mac);
        if (status != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to get remote MAC");
            return status;
        }

        memcpy(MLX5_ADDR_OF(qpc, qpc, primary_address_path.rmac_47_32), dest_mac,
               sc_verbs_mac_addr_2msbytes_len);
        memcpy(MLX5_ADDR_OF(qpc, qpc, primary_address_path.rmac_31_0),
               dest_mac + sc_verbs_mac_addr_2msbytes_len,
               sc_verbs_mac_addr_len - sc_verbs_mac_addr_2msbytes_len);
    }

    if (verbs_qp_attr->ah_attr.addr_type == DOCA_VERBS_ADDR_TYPE_IB_GRH) {
        DEVX_SET(qpc, qpc, primary_address_path.grh, 1);
    }

    if (m_verbs_device_attr->m_port_type == MLX5_CAP_PORT_TYPE_ETH) {
        uint8_t roce_version{};
        status = query_roce_version(m_ibv_ctx, verbs_qp_attr->ah_attr.sgid_index, roce_version);
        if (status != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to query roce version");
            return status;
        }

        if (roce_version >= MLX5_ROCE_ADDR_LAYOUT_ROCE_VERSION_VERSION_2_0) {
            // generate a random udp_sport
            uint16_t udp_sport = (uint16_t)random_in_range(m_verbs_device_attr->m_min_udp_sport,
                                                           m_verbs_device_attr->m_max_udp_sport);
            DOCA_LOG(LOG_INFO, "Generated udp_sport = %d", udp_sport);

            DEVX_SET(qpc, qpc, primary_address_path.udp_sport, udp_sport);
            DEVX_SET(qpc, qpc, primary_address_path.dscp,
                     verbs_qp_attr->ah_attr.traffic_class >> 2);
        }
    }

    DEVX_SET(qpc, qpc, primary_address_path.pkey_index, verbs_qp_attr->pkey_index);
    if (verbs_qp_attr->allow_remote_write == 1) {
        DEVX_SET(qpc, qpc, rwe, 1);
    }

    if ((attr_mask & DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ) &&
        verbs_qp_attr->allow_remote_read == 1) {
        DEVX_SET(qpc, qpc, rre, 1);
    }

    if (!(attr_mask & DOCA_VERBS_QP_ATTR_ATOMIC_MODE) &&
        (verbs_qp_attr->atomic_mode != DOCA_VERBS_QP_ATOMIC_MODE_NONE))
        DOCA_LOG(LOG_WARNING,
                 "verbs_qp_attr atomic_mode is set but attr_mask flag "
                 "DOCA_VERBS_QP_ATTR_ATOMIC_MODE is not set");

    if ((attr_mask & DOCA_VERBS_QP_ATTR_ATOMIC_MODE) &&
        (verbs_qp_attr->atomic_mode != DOCA_VERBS_QP_ATOMIC_MODE_NONE)) {
        DEVX_SET(qpc, qpc, rae, 1);
        DEVX_SET(qpc, qpc, atomic_mode, verbs_qp_attr->atomic_mode);
    }

    if (attr_mask & DOCA_VERBS_QP_ATTR_MAX_DEST_RD_ATOMIC)
        DEVX_SET(qpc, qpc, log_rra_max,
                 doca_internal_utils_log2(verbs_qp_attr->max_dest_rd_atomic));

    if ((attr_mask & DOCA_VERBS_QP_ATTR_LAG_TX_PORT_AFFINITY)) {
        status = is_lag_tx_port_affinity_attr_valid(verbs_qp_attr->lag_tx_port_affinity,
                                                    m_verbs_device_attr, DOCA_VERBS_QP_INIT2RTR);
        if (status != DOCA_SUCCESS) {
            return status;
        }

        DEVX_SET(qpc, qpc, lag_tx_port_affinity, verbs_qp_attr->lag_tx_port_affinity);
    }

    int mlx5_opt_param_mask{0};
    convert_doca_verbs_qp_attr_mask_to_legal_mlx5_qp_opt_param_mask(attr_mask, mlx5_opt_param_mask,
                                                                    DOCA_VERBS_QP_INIT2RTR);
    DEVX_SET(init2rtr_qp_in, in, opt_param_mask, mlx5_opt_param_mask);

    auto ret =
        doca_verbs_wrapper_mlx5dv_devx_obj_modify(m_qp_obj, in, sizeof(in), out, sizeof(out));
    if (ret != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to modify QP init2rtr, syndrome=0x%x",
                 DEVX_GET(nop_out, out, syndrome));
        return ret;
    }

    m_current_state = DOCA_VERBS_QP_STATE_RTR;
    m_addr_type = verbs_qp_attr->ah_attr.addr_type;

    DOCA_LOG(LOG_INFO, "DOCA IB Verbs QP %p: has been successfully moved to RTR state", this);

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_open::rtr2rts(struct doca_verbs_qp_attr_open *verbs_qp_attr,
                                         int attr_mask) noexcept {
    rtr2rts_qp_in in{0};
    rtr2rts_qp_out out{0};

    if (!is_rtr2rts_attrs_valid(attr_mask, m_qp_type)) {
        DOCA_LOG(LOG_ERR, "rtr2rts attrs are invalid");
        return DOCA_ERROR_INVALID_VALUE;
    }

    void *qpc = MLX5_ADDR_OF(rtr2rts_qp_in, &in, qpc);
    DEVX_SET(rtr2rts_qp_in, &in, opcode, MLX5_CMD_OP_RTR2RTS_QP);
    DEVX_SET(rtr2rts_qp_in, &in, qpn, m_qp_num);
    DEVX_SET(qpc, qpc, next_send_psn, verbs_qp_attr->sq_psn);
    if (attr_mask & DOCA_VERBS_QP_ATTR_ACK_TIMEOUT)
        DEVX_SET(qpc, qpc, primary_address_path.ack_timeout, verbs_qp_attr->ack_timeout);
    if (attr_mask & DOCA_VERBS_QP_ATTR_RETRY_CNT)
        DEVX_SET(qpc, qpc, retry_count, verbs_qp_attr->retry_cnt);
    if (attr_mask & DOCA_VERBS_QP_ATTR_RNR_RETRY)
        DEVX_SET(qpc, qpc, rnr_retry, verbs_qp_attr->rnr_retry);
    if (attr_mask & DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER)
        DEVX_SET(qpc, qpc, min_rnr_nak, verbs_qp_attr->min_rnr_timer);
    if (verbs_qp_attr->allow_remote_write == 1) {
        DEVX_SET(qpc, qpc, rwe, 1);
    }

    if ((attr_mask & DOCA_VERBS_QP_ATTR_ATOMIC_MODE) &&
        (verbs_qp_attr->atomic_mode != DOCA_VERBS_QP_ATOMIC_MODE_NONE)) {
        DEVX_SET(qpc, qpc, rae, 1);
        DEVX_SET(qpc, qpc, atomic_mode, verbs_qp_attr->atomic_mode);
    }

    if (attr_mask & DOCA_VERBS_QP_ATTR_MAX_QP_RD_ATOMIC)
        DEVX_SET(qpc, qpc, log_sra_max, doca_internal_utils_log2(verbs_qp_attr->max_rd_atomic));

    DEVX_SET(qpc, qpc, log_ack_req_freq, 8);

    int mlx5_opt_param_mask{0};
    convert_doca_verbs_qp_attr_mask_to_legal_mlx5_qp_opt_param_mask(attr_mask, mlx5_opt_param_mask,
                                                                    DOCA_VERBS_QP_RTR2RTS);

    DEVX_SET(rtr2rts_qp_in, &in, opt_param_mask, mlx5_opt_param_mask);

    auto ret =
        doca_verbs_wrapper_mlx5dv_devx_obj_modify(m_qp_obj, in, sizeof(in), out, sizeof(out));
    if (ret != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to modify QP rtr2rts");
        return ret;
    }

    m_current_state = DOCA_VERBS_QP_STATE_RTS;

    DOCA_LOG(LOG_INFO, "DOCA IB Verbs QP %p: has been successfully moved to RTS state", this);

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_open::rts2rts(struct doca_verbs_qp_attr_open *verbs_qp_attr,
                                         int attr_mask) noexcept {
    if (!is_rts2rts_attrs_valid(attr_mask, m_qp_type)) {
        DOCA_LOG(LOG_ERR, "rts2rts attrs are invalid");
        return DOCA_ERROR_INVALID_VALUE;
    }
    if ((attr_mask & DOCA_VERBS_QP_ATTR_AH_ATTR) && !verbs_qp_attr->ah_attr_enabled) {
        DOCA_LOG(LOG_ERR, "AH_ATTR mask is enabled but ah_attr=nullptr");
        return DOCA_ERROR_INVALID_VALUE;
    }

    rts2rts_qp_in in{0};
    rts2rts_qp_out out{0};

    void *qpc = MLX5_ADDR_OF(rts2rts_qp_in, in, qpc);
    DEVX_SET(rts2rts_qp_in, in, opcode, MLX5_CMD_OP_RTS2RTS_QP);
    DEVX_SET(rts2rts_qp_in, in, qpn, m_qp_num);

    if (attr_mask & DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER)
        DEVX_SET(qpc, qpc, min_rnr_nak, verbs_qp_attr->min_rnr_timer);
    if (verbs_qp_attr->allow_remote_write == 1) {
        DEVX_SET(qpc, qpc, rwe, 1);
    }

    if ((attr_mask & DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ) &&
        verbs_qp_attr->allow_remote_read == 1) {
        DEVX_SET(qpc, qpc, rre, 1);
    }

    if ((attr_mask & DOCA_VERBS_QP_ATTR_ATOMIC_MODE) &&
        (verbs_qp_attr->atomic_mode != DOCA_VERBS_QP_ATOMIC_MODE_NONE)) {
        DEVX_SET(qpc, qpc, rae, 1);
        DEVX_SET(qpc, qpc, atomic_mode, verbs_qp_attr->atomic_mode);
    }

    if (attr_mask & DOCA_VERBS_QP_ATTR_AH_ATTR) {
        DEVX_SET(qpc, qpc, primary_address_path.src_addr_index, verbs_qp_attr->ah_attr.sgid_index);

        if (m_verbs_device_attr->m_is_rts2rts_qp_dscp_supported &&
            m_verbs_device_attr->m_port_type == MLX5_CAP_PORT_TYPE_ETH) {
            uint8_t roce_version{};
            auto status =
                query_roce_version(m_ibv_ctx, verbs_qp_attr->ah_attr.sgid_index, roce_version);
            if (status != DOCA_SUCCESS) {
                DOCA_LOG(LOG_ERR, "Failed to query roce version");
                return status;
            }

            if (roce_version >= MLX5_ROCE_ADDR_LAYOUT_ROCE_VERSION_VERSION_2_0)
                DEVX_SET(qpc, qpc, primary_address_path.dscp,
                         verbs_qp_attr->ah_attr.traffic_class >> 2);
        }
    }

    if ((attr_mask & DOCA_VERBS_QP_ATTR_LAG_TX_PORT_AFFINITY)) {
        doca_error_t status = is_lag_tx_port_affinity_attr_valid(
            verbs_qp_attr->lag_tx_port_affinity, m_verbs_device_attr, DOCA_VERBS_QP_RTS2RTS);
        if (status != DOCA_SUCCESS) {
            return status;
        }

        DEVX_SET(qpc, qpc, lag_tx_port_affinity, verbs_qp_attr->lag_tx_port_affinity);
    }

    int mlx5_opt_param_mask{0};
    convert_doca_verbs_qp_attr_mask_to_legal_mlx5_qp_opt_param_mask(attr_mask, mlx5_opt_param_mask,
                                                                    DOCA_VERBS_QP_RTS2RTS);

    DEVX_SET(rts2rts_qp_in, in, opt_param_mask, mlx5_opt_param_mask);

    auto ret =
        doca_verbs_wrapper_mlx5dv_devx_obj_modify(m_qp_obj, in, sizeof(in), out, sizeof(out));
    if (ret != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to modify QP rts2rts");
        return ret;
    }

    m_current_state = DOCA_VERBS_QP_STATE_RTS;

    DOCA_LOG(LOG_INFO, "IB Verbs QP %p: has been successfully moved to RTS state", this);

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_open::qp2err(struct doca_verbs_qp_attr_open *verbs_qp_attr,
                                        int attr_mask) noexcept {
    qp_2err_in in{0};
    qp_2err_out out{0};

    if (!is_X2err_attrs_valid(attr_mask)) {
        DOCA_LOG(LOG_ERR, "X2err attrs are invalid");
        return DOCA_ERROR_INVALID_VALUE;
    }

    DEVX_SET(qp_2err_in, in, opcode, MLX5_CMD_OP_QP_2ERR);
    DEVX_SET(qp_2err_in, in, qpn, m_qp_num);

    auto ret =
        doca_verbs_wrapper_mlx5dv_devx_obj_modify(m_qp_obj, in, sizeof(in), out, sizeof(out));
    if (ret != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to modify QP 2err");
        return ret;
    }

    m_current_state = DOCA_VERBS_QP_STATE_ERR;

    DOCA_LOG(LOG_INFO, "DOCA IB Verbs QP %p: has been successfully moved to Error state", this);

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_open::qp2rst(struct doca_verbs_qp_attr_open *verbs_qp_attr,
                                        int attr_mask) noexcept {
    qp_2rst_in in{0};
    qp_2rst_out out{0};

    if (!is_X2rst_attrs_valid(attr_mask)) {
        DOCA_LOG(LOG_ERR, "X2rst attrs are invalid");
        return DOCA_ERROR_INVALID_VALUE;
    }

    DEVX_SET(qp_2rst_in, in, opcode, MLX5_CMD_OP_QP_2RST);
    DEVX_SET(qp_2rst_in, in, qpn, m_qp_num);

    auto ret =
        doca_verbs_wrapper_mlx5dv_devx_obj_modify(m_qp_obj, in, sizeof(in), out, sizeof(out));
    if (ret != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to modify QP 2rst");
        return ret;
    }

    m_current_state = DOCA_VERBS_QP_STATE_RST;

    DOCA_LOG(LOG_INFO, "DOCA IB Verbs QP %p: has been successfully moved to Reset state", this);

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_open::query_qp(
    struct doca_verbs_qp_attr_open *verbs_qp_attr,
    struct doca_verbs_qp_init_attr_open *verbs_qp_init_attr) noexcept {
    query_qp_in in{0};
    query_qp_out out{0};

    DEVX_SET(query_qp_in, in, opcode, MLX5_CMD_OP_QUERY_QP);
    DEVX_SET(query_qp_in, in, qpn, m_qp_num);

    auto ret = doca_verbs_wrapper_mlx5dv_devx_obj_query(m_qp_obj, in, sizeof(in), out, sizeof(out));
    if (ret != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to query QP");
        return DOCA_ERROR_DRIVER;
    }

    /* Set verbs_qp_attr with the QP information */
    const void *qpc = MLX5_ADDR_OF(query_qp_out, out, qpc);
    auto prm_qp_state = DEVX_GET(qpc, qpc, state);

    auto status =
        convert_prm_qp_state_to_doca_verbs_qp_state(prm_qp_state, verbs_qp_attr->current_state);
    if (status != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to get state, invalid qp state");
        return DOCA_ERROR_UNEXPECTED;
    }

    verbs_qp_attr->next_state = verbs_qp_attr->current_state;

    auto prm_mtu_size = DEVX_GET(qpc, qpc, mtu);
    status = convert_prm_mtu_size_to_doca_verbs_mtu_size(prm_mtu_size, verbs_qp_attr->path_mtu);
    if (status != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to get state, invalid MTU size");
        return DOCA_ERROR_UNEXPECTED;
    }

    verbs_qp_attr->rq_psn = DEVX_GET(qpc, qpc, next_rcv_psn);
    verbs_qp_attr->sq_psn = DEVX_GET(qpc, qpc, next_send_psn);
    verbs_qp_attr->dest_qp_num = DEVX_GET(qpc, qpc, remote_qpn);
    verbs_qp_attr->pkey_index = DEVX_GET(qpc, qpc, primary_address_path.pkey_index);
    verbs_qp_attr->port_num = DEVX_GET(qpc, qpc, primary_address_path.vhca_port_num);
    verbs_qp_attr->ack_timeout = DEVX_GET(qpc, qpc, primary_address_path.ack_timeout);
    verbs_qp_attr->counter_set_id = DEVX_GET(qpc, qpc, counter_set_id);
    verbs_qp_attr->retry_cnt = DEVX_GET(qpc, qpc, retry_count);
    verbs_qp_attr->rnr_retry = DEVX_GET(qpc, qpc, rnr_retry);
    verbs_qp_attr->min_rnr_timer = DEVX_GET(qpc, qpc, min_rnr_nak);
    verbs_qp_attr->allow_remote_write = DEVX_GET(qpc, qpc, rwe);
    verbs_qp_attr->allow_remote_read = DEVX_GET(qpc, qpc, rre);
    // verbs_qp_attr->atomic_mode = DEVX_GET(qpc, qpc, rae);
    verbs_qp_attr->max_rd_atomic = 1 << DEVX_GET(qpc, qpc, log_sra_max);
    verbs_qp_attr->max_dest_rd_atomic = 1 << DEVX_GET(qpc, qpc, log_rra_max);
    verbs_qp_attr->lag_tx_port_affinity = DEVX_GET(qpc, qpc, lag_tx_port_affinity);

    if (verbs_qp_attr->ah_attr_enabled != false) {
        verbs_qp_attr->ah_attr.addr_type = m_addr_type;
        verbs_qp_attr->ah_attr.dlid = DEVX_GET(qpc, qpc, primary_address_path.rlid);
        verbs_qp_attr->ah_attr.sl = DEVX_GET(qpc, qpc, primary_address_path.sl);
        verbs_qp_attr->ah_attr.sgid_index = DEVX_GET(qpc, qpc, primary_address_path.src_addr_index);
        verbs_qp_attr->ah_attr.static_rate = DEVX_GET(qpc, qpc, primary_address_path.stat_rate);
        verbs_qp_attr->ah_attr.hop_limit = DEVX_GET(qpc, qpc, primary_address_path.hop_limit);
        verbs_qp_attr->ah_attr.traffic_class = DEVX_GET(qpc, qpc, primary_address_path.tclass);

        memcpy(verbs_qp_attr->ah_attr.gid.raw,
               MLX5_ADDR_OF(qpc, qpc, primary_address_path.rgid_rip),
               sizeof(struct doca_verbs_gid));
    }

    /* Set verbs_qp_init_attr with the QP information */
    verbs_qp_init_attr->send_cq = m_init_attr.send_cq;
    verbs_qp_init_attr->receive_cq = m_init_attr.receive_cq;
    verbs_qp_init_attr->sq_sig_all = m_init_attr.sq_sig_all;
    verbs_qp_init_attr->qp_context = m_init_attr.qp_context;
    verbs_qp_init_attr->pd = m_pd;
    verbs_qp_init_attr->sq_wr = m_sq_size_wr;
    verbs_qp_init_attr->rq_wr = m_rq_size;
    verbs_qp_init_attr->receive_max_sges = m_rcv_max_sges;
    verbs_qp_init_attr->user_index = DEVX_GET(qpc, qpc, user_index);
    verbs_qp_init_attr->qp_type = m_qp_type;
    verbs_qp_init_attr->send_max_sges = m_send_max_sges;
    verbs_qp_init_attr->max_inline_data = m_init_attr.max_inline_data;
    verbs_qp_init_attr->external_umem = m_init_attr.external_umem;
    verbs_qp_init_attr->external_umem_offset = m_init_attr.external_umem_offset;
    verbs_qp_init_attr->external_uar = m_init_attr.external_uar;
    verbs_qp_init_attr->core_direct_master = m_init_attr.core_direct_master;
    verbs_qp_init_attr->send_dbr_mode = m_init_attr.send_dbr_mode;

    if (DEVX_GET(qpc, qpc, dp_ordering_0) == (PRIV_DOCA_MLX5_DP_ORDERING_IBTA & 0x1) &&
        (DEVX_GET(qpc, qpc, dp_ordering_1) << 1) == (PRIV_DOCA_MLX5_DP_ORDERING_IBTA & 0x2))
        verbs_qp_init_attr->ordering_semantic = DOCA_VERBS_QP_ORDERING_SEMANTIC_IBTA;
    if (DEVX_GET(qpc, qpc, dp_ordering_0) == (PRIV_DOCA_MLX5_DP_ORDERING_OOO_RW & 0x1) &&
        (DEVX_GET(qpc, qpc, dp_ordering_1) << 1) == (PRIV_DOCA_MLX5_DP_ORDERING_OOO_RW & 0x2))
        verbs_qp_init_attr->ordering_semantic = DOCA_VERBS_QP_ORDERING_SEMANTIC_OOO_RW;
    if (DEVX_GET(qpc, qpc, dp_ordering_0) == (PRIV_DOCA_MLX5_DP_ORDERING_OOO_ALL & 0x1) &&
        (DEVX_GET(qpc, qpc, dp_ordering_1) << 1) == (PRIV_DOCA_MLX5_DP_ORDERING_OOO_ALL & 0x2))
        verbs_qp_init_attr->ordering_semantic = DOCA_VERBS_QP_ORDERING_SEMANTIC_OOO_ALL;

    return DOCA_SUCCESS;
}

void doca_verbs_qp_open::create() {
    auto status{DOCA_SUCCESS};
    m_pd = m_init_attr.pd;

    if ((m_init_attr.external_umem != nullptr && m_init_attr.external_umem_dbr == nullptr) ||
        (m_init_attr.external_umem == nullptr && m_init_attr.external_umem_dbr != nullptr)) {
        DOCA_LOG(LOG_ERR, "Both UMEM should be either external or internal");
        throw DOCA_ERROR_INVALID_VALUE;
    }

    /* Query device attr */
    status = doca_verbs_query_device(m_ibv_ctx, &m_verbs_device_attr);
    if (status != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to query device attr");
        throw DOCA_ERROR_INVALID_VALUE;
    }

    if (m_init_attr.qp_type != DOCA_VERBS_QP_TYPE_RC) {
        DOCA_LOG(LOG_ERR, "QP type is not valid");
        throw DOCA_ERROR_INVALID_VALUE;
    }

    if ((m_init_attr.send_dbr_mode == DOCA_VERBS_QP_SEND_DBR_MODE_NO_DBR_EXT) &&
        (m_verbs_device_attr->m_send_dbr_mode_no_dbr_ext == 0)) {
        DOCA_LOG(LOG_ERR, "No DBR-ext support is not supported by the device");
        throw DOCA_ERROR_NOT_SUPPORTED;
    }

    if (m_init_attr.emulate_no_dbr_ext &&
        m_init_attr.send_dbr_mode == DOCA_VERBS_QP_SEND_DBR_MODE_NO_DBR_EXT) {
        DOCA_LOG(LOG_ERR, "emulate_no_dbr_ext and send_dbr_mode NO_DBR_EXT are not compatible");
        throw DOCA_ERROR_INVALID_VALUE;
    }

    uint32_t log_rq_size{0};
    uint32_t log_stride{0};
    uint32_t log_sq_size_wqebb{0};

    /* Calculate Work Queue sizes */
    if (m_init_attr.rq_wr > 0 && m_init_attr.srq == nullptr) {
        if (m_init_attr.rq_wr > m_verbs_device_attr->m_max_qp_wr) {
            DOCA_LOG(LOG_ERR, "Failed to create IB Verbs QP: rq_wr is too big");
            throw DOCA_ERROR_INVALID_VALUE;
        }
        if (m_init_attr.receive_max_sges == 0) {
            DOCA_LOG(
                LOG_ERR,
                "Failed to create IB Verbs QP: rq_wr is greater than 0 but receive_max_sges is 0");
            throw DOCA_ERROR_INVALID_VALUE;
        }
        m_rcv_max_sges = doca_internal_utils_next_power_of_two(m_init_attr.receive_max_sges);
        /* Calculate receive_wqe size */
        m_rcv_wqe_size = m_rcv_max_sges * DOCA_VERBS_DATA_SEG_SIZE_IN_BYTES;
        if (m_rcv_wqe_size > m_verbs_device_attr->m_max_rq_desc_size) {
            DOCA_LOG(LOG_ERR, "Failed to create IB Verbs QP: rcv_max_sges is too big");
            throw DOCA_ERROR_INVALID_VALUE;
        }
        m_log_rcv_wqe_size = static_cast<uint8_t>(doca_internal_utils_log2(m_rcv_wqe_size));
        log_stride = m_log_rcv_wqe_size - sc_verbs_qp_log_rq_stride_shift;

        /* Calculate RQ size in bytes */
        auto rq_size_bytes = static_cast<uint32_t>(
            doca_internal_utils_next_power_of_two(m_init_attr.rq_wr * m_rcv_wqe_size));
        /* Minimum size of RQ is 64 bytes */
        rq_size_bytes = MAX(rq_size_bytes, DOCA_VERBS_WQEBB_SIZE);
        /* Calculate RQ size in receive_wqe units */
        m_rq_size = rq_size_bytes / m_rcv_wqe_size;
        log_rq_size = doca_internal_utils_log2(m_rq_size);
    }

    if (m_init_attr.sq_wr > 0) {
        // This check is done in rdma-core
        if (m_init_attr.sq_wr > (0x7fffffff / m_verbs_device_attr->m_max_sq_desc_size)) {
            DOCA_LOG(LOG_ERR, "Failed to create IB Verbs QP: sq_wr is too big");
            throw DOCA_ERROR_INVALID_VALUE;
        }
        if (m_init_attr.send_max_sges == 0) {
            DOCA_LOG(
                LOG_ERR,
                "Failed to create IB Verbs QP: sq_wr is greater than 0 but send_max_sges is 0");
            throw DOCA_ERROR_INVALID_VALUE;
        }
        m_send_max_sges = m_init_attr.send_max_sges;
        /* Calculate Send WQE size, which is the size of one control segment, size of one rdma
         * segment and a single data segment multiplied by the maximum number of send SGEs */
        uint32_t send_wqe_size =
            sizeof(struct doca_gpunetio_ib_mlx5_wqe_ctrl_seg) +
            sizeof(struct doca_gpunetio_ib_mlx5_wqe_raddr_seg) +
            (m_init_attr.send_max_sges * sizeof(struct doca_gpunetio_ib_mlx5_wqe_data_seg));
        if (send_wqe_size > m_verbs_device_attr->m_max_sq_desc_size) {
            DOCA_LOG(LOG_ERR, "Failed to create IB Verbs QP: send_max_sges is too big");
            throw DOCA_ERROR_INVALID_VALUE;
        }

        uint32_t send_wqe_inline_size{};
        if (m_init_attr.max_inline_data > 0) {
            /* Calculate inline data segment size, which is composed of:
             * - size of mlx5_wqe_inl_data_seg (4 Bytes for byte_count and is_inline
             * attributes)
             * - max_inline_data size */
            uint32_t inline_data_seg_size =
                sizeof(struct doca_gpunetio_ib_mlx5_wqe_inl_data_seg) + m_init_attr.max_inline_data;
            /* Align the size to OCTOWORD_SIZE (16 bytes) */
            inline_data_seg_size =
                doca_internal_utils_align_up_uint64(inline_data_seg_size, DOCA_VERBS_OCTOWORD_SIZE);
            /* Calculate Send WQE with inline data size, which is the size of one control
             * segment, size of one rdma segment and the total inline data segment size */
            send_wqe_inline_size = sizeof(struct doca_gpunetio_ib_mlx5_wqe_ctrl_seg) +
                                   sizeof(struct doca_gpunetio_ib_mlx5_wqe_raddr_seg) +
                                   inline_data_seg_size;
            if (send_wqe_inline_size > m_verbs_device_attr->m_max_sq_desc_size) {
                DOCA_LOG(LOG_ERR, "Failed to create IB Verbs QP: max_inline_data is too big");
                throw DOCA_ERROR_INVALID_VALUE;
            }
        }

        /* Set m_send_wqe_size to the maximum value between the sizes of send_wqe_size and
         * send_wqe_inline_size
         */
        m_send_wqe_size = MAX(send_wqe_size, send_wqe_inline_size);

        /* Align size of send_wqe_size to WQEBB size */
        m_send_wqe_size =
            doca_internal_utils_align_up_uint32(m_send_wqe_size, DOCA_VERBS_WQEBB_SIZE);
        /* Calculate sq_size in bytes */
        auto sq_size_bytes = static_cast<uint32_t>(
            doca_internal_utils_next_power_of_two(m_send_wqe_size * m_init_attr.sq_wr));
        /* Calculate sq_size in wqebb units */
        m_sq_size_wqebb = sq_size_bytes / DOCA_VERBS_WQEBB_SIZE;
        if (m_sq_size_wqebb > m_verbs_device_attr->m_max_send_wqebb) {
            DOCA_LOG(LOG_ERR, "Failed to create IB Verbs QP: sq_wr is too big");
            throw DOCA_ERROR_INVALID_VALUE;
        }
        log_sq_size_wqebb = doca_internal_utils_log2(m_sq_size_wqebb);
        /* Calculate sq_size in Work Request units */
        m_sq_size_wr = sq_size_bytes / m_send_wqe_size;

        /* Due to alignments we may have more space for inline data */
        if (m_init_attr.max_inline_data > 0) {
            m_init_attr.max_inline_data =
                m_send_wqe_size - (sizeof(struct doca_gpunetio_ib_mlx5_wqe_ctrl_seg) +
                                   sizeof(struct doca_gpunetio_ib_mlx5_wqe_raddr_seg) +
                                   sizeof(struct doca_gpunetio_ib_mlx5_wqe_inl_data_seg));
            m_max_inline_data_length = m_init_attr.max_inline_data;
        }
    }

    uint32_t uar_id{};
    if (m_init_attr.external_uar == nullptr) {
        /* Case of internal UAR */
        auto uar_status = doca_verbs_wrapper_mlx5dv_devx_alloc_uar(
            m_ibv_ctx, MLX5DV_UAR_ALLOC_TYPE_BF, &m_uar_obj);
        if (uar_status != DOCA_SUCCESS) {
            uar_status = doca_verbs_wrapper_mlx5dv_devx_alloc_uar(
                m_ibv_ctx, MLX5DV_UAR_ALLOC_TYPE_NC, &m_uar_obj);
            if (uar_status != DOCA_SUCCESS) {
                DOCA_LOG(LOG_ERR, "Failed to create UAR");
                throw DOCA_ERROR_DRIVER;
            }
        }

        m_uar_db_reg = reinterpret_cast<uint64_t *>(m_uar_obj->reg_addr);
        uar_id = m_uar_obj->page_id;
    } else {
        /* Case of external UAR */
        status = doca_verbs_uar_id_get(m_init_attr.external_uar, &uar_id);
        if (status != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to get external UAR ID");
            throw status;
        }

        void *reg_addr{};
        if (m_init_attr.send_dbr_mode == DOCA_VERBS_QP_SEND_DBR_MODE_DBR_VALID) {
            status = doca_verbs_uar_reg_addr_get(m_init_attr.external_uar, &reg_addr);
        } else {
            status = doca_verbs_uar_dbr_less_addr_get(m_init_attr.external_uar, &reg_addr);
        }
        if (status != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to get external UAR reg_addr");
            throw status;
        }
        m_uar_db_reg = reinterpret_cast<uint64_t *>(reg_addr);
    }

    uint32_t dbr_umem_id{0};
    uint64_t dbr_umem_offset{0};
    uint32_t wq_umem_id{0};
    uint64_t wq_umem_offset{0};

    if (m_init_attr.external_umem == nullptr) {
        auto db_umem_offset =
            (m_rq_size * m_rcv_wqe_size) + (m_sq_size_wqebb * DOCA_VERBS_WQEBB_SIZE);
        /* Align the Work Queue size to cacheline size for better performance */
        db_umem_offset =
            doca_internal_utils_align_up_uint32(db_umem_offset, DOCA_VERBS_CACHELINE_SIZE);

        /* Case of internal umem */
        auto total_umem_size = doca_internal_utils_align_up_uint32(
            db_umem_offset + sc_verbs_qp_doorbell_size, DOCA_VERBS_PAGE_SIZE);

        m_umem_buf = (uint8_t *)memalign(DOCA_VERBS_PAGE_SIZE, total_umem_size);

        memset(m_umem_buf, 0, total_umem_size);

        m_wq_buf = m_umem_buf;
        m_rq_buf = m_wq_buf;
        m_sq_buf = m_wq_buf + ((uintptr_t)m_rq_size << m_log_rcv_wqe_size);

        auto umem_status = doca_verbs_wrapper_mlx5dv_devx_umem_reg(m_ibv_ctx, m_wq_buf,
                                                                   total_umem_size, 0, &m_umem_obj);
        if (umem_status != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to create QP UMEM");
            throw DOCA_ERROR_DRIVER;
        }

        wq_umem_offset = 0;
        wq_umem_id = m_umem_obj->umem_id;
        dbr_umem_offset = db_umem_offset;
        dbr_umem_id = wq_umem_id;

        m_db_buffer = reinterpret_cast<uint32_t *>(m_wq_buf + db_umem_offset);
    } else {
        uint8_t *tmp_db_buffer;

        /* Case of external umem for wq and dbr */
        status = doca_verbs_umem_get_address(m_init_attr.external_umem,
                                             reinterpret_cast<void **>(&m_wq_buf));
        if (status != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to get external umem address");
            throw status;
        }

        wq_umem_offset = m_init_attr.external_umem_offset;
        m_wq_buf += wq_umem_offset;
        m_rq_buf = m_wq_buf;
        m_sq_buf = m_wq_buf + ((uintptr_t)m_rq_size << m_log_rcv_wqe_size);

        status = doca_verbs_umem_get_id(m_init_attr.external_umem, &wq_umem_id);
        if (status != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to get external umem id");
            throw status;
        }

        /* Case of external umem */
        status = doca_verbs_umem_get_address(m_init_attr.external_umem_dbr,
                                             reinterpret_cast<void **>(&tmp_db_buffer));
        if (status != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to get external umem address");
            throw status;
        }

        status = doca_verbs_umem_get_id(m_init_attr.external_umem_dbr, &dbr_umem_id);
        if (status != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to get external umem id");
            throw status;
        }

        dbr_umem_offset = m_init_attr.external_umem_dbr_offset;
        m_db_buffer = reinterpret_cast<uint32_t *>(tmp_db_buffer + dbr_umem_offset);
    }

    /* Create QP object */
    status = create_qp_obj(uar_id, log_rq_size, log_sq_size_wqebb, log_stride, dbr_umem_offset,
                           dbr_umem_id, wq_umem_offset, wq_umem_id, &m_init_attr);
    if (status != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to create QP object");
        throw DOCA_ERROR_DRIVER;
    }

    DOCA_LOG(LOG_INFO, "DOCA IB Verbs QP %p: has been successfully created", this);
}

doca_error_t doca_verbs_qp_open::destroy() noexcept {
    doca_error_t ret = DOCA_SUCCESS;

    if (m_verbs_device_attr) {
        auto status = doca_verbs_device_attr_free(m_verbs_device_attr);
        if (status != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to free device attr");
            return DOCA_ERROR_INVALID_VALUE;
        }
        m_verbs_device_attr = nullptr;
    }

    if (m_qp_obj) {
        ret = doca_verbs_wrapper_mlx5dv_devx_obj_destroy(m_qp_obj);
        if (ret != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to destroy QP object");
            return DOCA_ERROR_DRIVER;
        }
        m_qp_obj = nullptr;
    }

    if (m_uar_obj) {
        doca_verbs_wrapper_mlx5dv_devx_free_uar(m_uar_obj);
        m_uar_obj = nullptr;
    }

    if (m_umem_obj) {
        ret = doca_verbs_wrapper_mlx5dv_devx_umem_dereg(m_umem_obj);
        if (ret != DOCA_SUCCESS) {
            DOCA_LOG(LOG_ERR, "Failed to destroy UMEM object");
            return DOCA_ERROR_DRIVER;
        }
        m_umem_obj = nullptr;
    }

    if (m_umem_buf) {
        free(m_umem_buf);
        m_umem_buf = nullptr;
    }

    return DOCA_SUCCESS;
}

doca_verbs_qp_open::doca_verbs_qp_open(struct ibv_context *ibv_ctx,
                                       struct doca_verbs_qp_init_attr_open *verbs_qp_init_attr)
    : m_ibv_ctx(ibv_ctx) {
    if (verbs_qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to create QP, verbs_qp_init_attr is NULL");
        throw std::invalid_argument("verbs_qp_init_attr is NULL");
    }

    m_init_attr.pd = verbs_qp_init_attr->pd;
    m_init_attr.send_cq = verbs_qp_init_attr->send_cq;
    m_init_attr.receive_cq = verbs_qp_init_attr->receive_cq;
    m_init_attr.srq = verbs_qp_init_attr->srq;
    m_init_attr.external_umem = verbs_qp_init_attr->external_umem;
    m_init_attr.external_umem_dbr = verbs_qp_init_attr->external_umem_dbr;
    m_init_attr.external_uar = verbs_qp_init_attr->external_uar;
    m_init_attr.external_umem_offset = verbs_qp_init_attr->external_umem_offset;
    m_init_attr.external_umem_dbr_offset = verbs_qp_init_attr->external_umem_dbr_offset;
    m_init_attr.sq_sig_all = verbs_qp_init_attr->sq_sig_all;
    m_init_attr.sq_wr = verbs_qp_init_attr->sq_wr;
    m_init_attr.rq_wr = verbs_qp_init_attr->rq_wr;
    m_init_attr.send_max_sges = verbs_qp_init_attr->send_max_sges;
    m_init_attr.receive_max_sges = verbs_qp_init_attr->receive_max_sges;
    m_init_attr.max_inline_data = verbs_qp_init_attr->max_inline_data;
    m_init_attr.user_index = verbs_qp_init_attr->user_index;
    m_init_attr.qp_type = verbs_qp_init_attr->qp_type;
    m_init_attr.qp_context = verbs_qp_init_attr->qp_context;
    m_init_attr.send_cqn = verbs_qp_init_attr->send_cqn;
    m_init_attr.receive_cqn = verbs_qp_init_attr->receive_cqn;
    m_init_attr.core_direct_master = verbs_qp_init_attr->core_direct_master;
    m_init_attr.send_dbr_mode = verbs_qp_init_attr->send_dbr_mode;
    m_init_attr.emulate_no_dbr_ext = verbs_qp_init_attr->emulate_no_dbr_ext;
    m_init_attr.ordering_semantic = verbs_qp_init_attr->ordering_semantic;
    m_init_attr.is_ordering_semantic_set = verbs_qp_init_attr->is_ordering_semantic_set;

    try {
        create();
    } catch (...) {
        (void)destroy();
        DOCA_LOG(LOG_ERR, "Failed to create QP");
        throw;
    }
}

doca_verbs_qp_open::~doca_verbs_qp_open() { static_cast<void>(destroy()); }

uint32_t doca_verbs_qp_open::get_qpn() const noexcept { return m_qp_num; }

void *doca_verbs_qp_open::get_dbr_addr() const noexcept { return (void *)m_db_buffer; }

void *doca_verbs_qp_open::get_uar_addr() const noexcept { return (void *)m_uar_db_reg; }

enum doca_verbs_uar_allocation_type doca_verbs_qp_open::get_uar_mtype() const noexcept {
    return m_init_attr.external_uar->allocation_type;
}

void *doca_verbs_qp_open::get_sq_buf() const noexcept { return m_sq_buf; }

void *doca_verbs_qp_open::get_rq_buf() const noexcept { return (void *)m_wq_buf; }

uint32_t doca_verbs_qp_open::get_sq_size_wqebb() const noexcept { return m_sq_size_wqebb; }

uint32_t doca_verbs_qp_open::get_rq_size() const noexcept { return m_rq_size; }

uint32_t doca_verbs_qp_open::get_rcv_wqe_size() const noexcept { return m_rcv_wqe_size; }

doca_verbs_cq_t *doca_verbs_qp_open::get_cq_sq() const noexcept { return m_init_attr.send_cq; }

doca_verbs_cq_t *doca_verbs_qp_open::get_cq_rq() const noexcept { return m_init_attr.receive_cq; }

enum doca_verbs_qp_send_dbr_mode doca_verbs_qp_open::get_send_dbr_mode() const noexcept {
    return static_cast<enum doca_verbs_qp_send_dbr_mode>(m_init_attr.send_dbr_mode);
}

bool doca_verbs_qp_open::get_emulate_no_dbr_ext() const noexcept {
    return m_init_attr.emulate_no_dbr_ext;
}

/**********************************************************************************************************************
 * Public API functions
 *********************************************************************************************************************/

doca_error_t doca_verbs_qp_init_attr_create(doca_verbs_qp_init_attr_t **qp_init_attr) {
    doca_verbs_qp_init_attr_t *attr_ = nullptr;

    attr_ = (doca_verbs_qp_init_attr_t *)calloc(1, sizeof(doca_verbs_qp_init_attr_t));
    if (attr_ == nullptr) {
        DOCA_LOG(LOG_ERR, "error in %s: failed to allocate memory for doca_verbs_qp_init_attr_t",
                 __func__);
        return DOCA_ERROR_NO_MEMORY;
    }

    /* Try with DOCA SDK first */
    auto err = doca_verbs_sdk_wrapper_qp_init_attr_create(&(attr_->sdk));
    if (err == DOCA_SDK_WRAPPER_SUCCESS) {
        DOCA_LOG(LOG_INFO, "Use DOCA Verbs QP Init Attr SDK", __func__);
        attr_->type = DOCA_VERBS_SDK_LIB_TYPE_SDK;
        (*qp_init_attr) = attr_;
        return DOCA_SUCCESS;
    } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
        DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
        goto exit_error;
    }

    /* In case of DOCA_SDK_WRAPPER_NOT_FOUND or DOCA_SDK_WRAPPER_NOT_SUPPORTED, just rely on open
     * version */
    DOCA_LOG(LOG_INFO, "Use DOCA Verbs QP Init Attr open", __func__);

    attr_->type = DOCA_VERBS_SDK_LIB_TYPE_OPEN;

    try {
        attr_->open = new doca_verbs_qp_init_attr_open();
        DOCA_LOG(LOG_INFO, "doca_verbs_qp_init_attr_open=%p was created", attr_);
        (*qp_init_attr) = attr_;
        return DOCA_SUCCESS;
    } catch (...) {
        DOCA_LOG(LOG_ERR, "doca_verbs_qp_init_attr_open allocation failed");
        goto exit_error;
    }

exit_error:
    if (attr_ != nullptr) {
        if (attr_->open) delete attr_->open;
        free(attr_);
    }

    return DOCA_ERROR_INITIALIZATION;
}

doca_error_t doca_verbs_qp_init_attr_destroy(doca_verbs_qp_init_attr_t *qp_init_attr) {
    doca_error_t status = DOCA_SUCCESS;

    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to destroy qp_init_attr: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_destroy(qp_init_attr->sdk);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            qp_init_attr->sdk = nullptr;
            goto exit;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            status = DOCA_ERROR_UNEXPECTED;
            goto exit;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        status = DOCA_ERROR_INVALID_VALUE;
        goto exit;
    }

exit:
    if (qp_init_attr->open) delete qp_init_attr->open;
    memset(qp_init_attr, 0, sizeof(doca_verbs_qp_init_attr_t));
    free(qp_init_attr);

    return status;
}

doca_error_t doca_verbs_qp_init_attr_set_pd(doca_verbs_qp_init_attr_t *qp_init_attr,
                                            doca_dev_t *net_dev) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set pd: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_set_pd(qp_init_attr->sdk, net_dev);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (net_dev == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set pd: parameter net_dev is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (net_dev->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        DOCA_LOG(LOG_ERR, "Failed to set pd: parameter net_dev is SDK type");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->pd = net_dev->open->get_pd();

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_send_cq(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                 doca_verbs_cq_t *send_cq) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set send_cq: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (send_cq == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set send_cq: parameter send_cq is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_set_send_cq(qp_init_attr->sdk, send_cq);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->send_cq = send_cq;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_receive_cq(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                    doca_verbs_cq_t *receive_cq) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set receive_cq: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (receive_cq == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set receive_cq: parameter receive_cq is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err =
            doca_verbs_sdk_wrapper_qp_init_attr_set_receive_cq(qp_init_attr->sdk, receive_cq);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->receive_cq = receive_cq;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_sq_sig_all(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                    int sq_sig_all) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set sq_sig_all: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err =
            doca_verbs_sdk_wrapper_qp_init_attr_set_sq_sig_all(qp_init_attr->sdk, sq_sig_all);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->sq_sig_all = sq_sig_all;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_sq_wr(doca_verbs_qp_init_attr_t *qp_init_attr,
                                               uint32_t sq_wr) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set sq_wr: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_set_sq_wr(qp_init_attr->sdk, sq_wr);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->sq_wr = sq_wr;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_rq_wr(doca_verbs_qp_init_attr_t *qp_init_attr,
                                               uint32_t rq_wr) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set rq_wr: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_set_rq_wr(qp_init_attr->sdk, rq_wr);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->rq_wr = rq_wr;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_send_max_sges(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                       uint32_t send_max_sges) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set send_max_sges: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err =
            doca_verbs_sdk_wrapper_qp_init_attr_set_send_max_sges(qp_init_attr->sdk, send_max_sges);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->send_max_sges = send_max_sges;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_receive_max_sges(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                          uint32_t receive_max_sges) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set receive_max_sges: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_set_receive_max_sges(qp_init_attr->sdk,
                                                                            receive_max_sges);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->receive_max_sges = receive_max_sges;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_max_inline_data(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                         uint32_t max_inline_data) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set max_inline_data: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_set_max_inline_data(qp_init_attr->sdk,
                                                                           max_inline_data);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->max_inline_data = max_inline_data;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_user_index(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                    uint32_t user_index) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set user_index: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err =
            doca_verbs_sdk_wrapper_qp_init_attr_set_user_index(qp_init_attr->sdk, user_index);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->user_index = user_index;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_qp_type(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                 uint32_t qp_type) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set qp_type: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_set_qp_type(qp_init_attr->sdk, qp_type);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->qp_type = qp_type;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_external_umem(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                       doca_verbs_umem_t *external_umem,
                                                       uint64_t external_umem_offset) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set external_umem: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (external_umem == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set external_umem: parameter external_umem is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_set_external_umem(
            qp_init_attr->sdk, external_umem, external_umem_offset);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->external_umem = external_umem;
    qp_init_attr->open->external_umem_offset = external_umem_offset;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_external_umem_dbr(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                           doca_verbs_umem_t *external_umem_dbr,
                                                           uint64_t external_umem_dbr_offset) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set external_umem_dbr: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (external_umem_dbr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set external_umem_dbr: parameter external_umem_dbr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_set_external_umem_dbr(
            qp_init_attr->sdk, external_umem_dbr, external_umem_dbr_offset);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->external_umem_dbr = external_umem_dbr;
    qp_init_attr->open->external_umem_dbr_offset = external_umem_dbr_offset;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_external_uar(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                      doca_verbs_uar_t *external_uar) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set external_uar: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (external_uar == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set external_uar: parameter external_uar is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err =
            doca_verbs_sdk_wrapper_qp_init_attr_set_external_uar(qp_init_attr->sdk, external_uar);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->external_uar = external_uar;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_qp_context(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                    void *qp_context) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set qp_context: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err =
            doca_verbs_sdk_wrapper_qp_init_attr_set_qp_context(qp_init_attr->sdk, qp_context);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->qp_context = qp_context;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_core_direct_master(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                            uint8_t core_direct_master) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set core_direct_master: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (core_direct_master != 0x0 && core_direct_master != 0x1) {
        DOCA_LOG(LOG_ERR, "Failed to set core_direct_master: invalid input value %d",
                 core_direct_master);
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_set_core_direct_master(qp_init_attr->sdk,
                                                                              core_direct_master);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->core_direct_master = core_direct_master;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_send_dbr_mode(
    doca_verbs_qp_init_attr_t *qp_init_attr, enum doca_verbs_qp_send_dbr_mode send_dbr_mode) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set send_dbr_mode: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err =
            doca_verbs_sdk_wrapper_qp_init_attr_set_send_dbr_mode(qp_init_attr->sdk, send_dbr_mode);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->send_dbr_mode = send_dbr_mode;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_get_send_dbr_mode(
    const doca_verbs_qp_init_attr_t *qp_init_attr,
    enum doca_verbs_qp_send_dbr_mode *send_dbr_mode) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set send_dbr_mode: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err =
            doca_verbs_sdk_wrapper_qp_init_attr_get_send_dbr_mode(qp_init_attr->sdk, send_dbr_mode);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP init attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    *send_dbr_mode =
        static_cast<enum doca_verbs_qp_send_dbr_mode>(qp_init_attr->open->send_dbr_mode);

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_emulate_no_dbr_ext(doca_verbs_qp_init_attr_t *qp_init_attr,
                                                            bool emulate_no_dbr_ext) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set send_dbr_mode: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        DOCA_LOG(LOG_ERR, "Failed to set emulate_no_dbr_ext: not supported by DOCA SDK");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->emulate_no_dbr_ext = emulate_no_dbr_ext;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_get_emulate_no_dbr_ext(
    const doca_verbs_qp_init_attr_t *qp_init_attr, bool *emulate_no_dbr_ext) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get send_dbr_mode: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        DOCA_LOG(LOG_ERR, "Failed to get emulate_no_dbr_ext: not supported by DOCA SDK");
        return DOCA_ERROR_INVALID_VALUE;
    }

    *emulate_no_dbr_ext = qp_init_attr->open->emulate_no_dbr_ext;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_ordering_semantic(
    doca_verbs_qp_init_attr_t *qp_init_attr,
    enum doca_verbs_qp_ordering_semantic ordering_semantic) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set ordering_semantic: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_set_ordering_semantic(qp_init_attr->sdk,
                                                                             ordering_semantic);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        } else if (err == DOCA_SDK_WRAPPER_NOT_SUPPORTED) {
            DOCA_LOG(LOG_INFO,
                     "DOCA SDK installation doesn't support QP init attribute setter "
                     "set_ordering_semantic",
                     __func__);
            return DOCA_ERROR_NOT_SUPPORTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (ordering_semantic != DOCA_VERBS_QP_ORDERING_SEMANTIC_IBTA &&
        ordering_semantic != DOCA_VERBS_QP_ORDERING_SEMANTIC_OOO_RW &&
        ordering_semantic != DOCA_VERBS_QP_ORDERING_SEMANTIC_OOO_ALL) {
        DOCA_LOG(LOG_ERR, "Invalid ordering_semantic value provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->is_ordering_semantic_set = true;
    qp_init_attr->open->ordering_semantic = ordering_semantic;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_get_ordering_semantic(
    const doca_verbs_qp_init_attr_t *qp_init_attr,
    enum doca_verbs_qp_ordering_semantic *ordering_semantic) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get ordering_semantic: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (ordering_semantic == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get ordering_semantic: parameter ordering_semantic is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_init_attr_get_ordering_semantic(qp_init_attr->sdk,
                                                                             ordering_semantic);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        } else if (err == DOCA_SDK_WRAPPER_NOT_SUPPORTED) {
            DOCA_LOG(LOG_INFO,
                     "DOCA SDK installation doesn't support QP init attribute getter "
                     "get_ordering_semantic",
                     __func__);
            return DOCA_ERROR_NOT_SUPPORTED;
        }
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP init attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    *ordering_semantic = qp_init_attr->open->ordering_semantic;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_create(doca_verbs_qp_attr_t **qp_attr) {
    doca_verbs_qp_attr_t *attr_ = nullptr;

    attr_ = (doca_verbs_qp_attr_t *)calloc(1, sizeof(doca_verbs_qp_attr_t));
    if (attr_ == nullptr) {
        DOCA_LOG(LOG_ERR, "error in %s: failed to allocate memory for doca_verbs_qp_attr_t",
                 __func__);
        return DOCA_ERROR_NO_MEMORY;
    }

    /* Try with DOCA SDK first */
    auto err = doca_verbs_sdk_wrapper_qp_attr_create(&(attr_->sdk));
    if (err == DOCA_SDK_WRAPPER_SUCCESS) {
        DOCA_LOG(LOG_INFO, "Use DOCA Verbs QP Attr SDK", __func__);
        attr_->type = DOCA_VERBS_SDK_LIB_TYPE_SDK;
        (*qp_attr) = attr_;
        return DOCA_SUCCESS;
    } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
        DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
        goto exit_error;
    }

    /* In case of DOCA_SDK_WRAPPER_NOT_FOUND or DOCA_SDK_WRAPPER_NOT_SUPPORTED, just rely on open
     * version */
    DOCA_LOG(LOG_INFO, "Use DOCA Verbs QP Attr open", __func__);

    attr_->type = DOCA_VERBS_SDK_LIB_TYPE_OPEN;

    try {
        attr_->open = new doca_verbs_qp_attr_open();
        DOCA_LOG(LOG_INFO, "doca_verbs_qp_attr_open=%p was created", attr_);
        (*qp_attr) = attr_;
        return DOCA_SUCCESS;
    } catch (...) {
        DOCA_LOG(LOG_ERR, "doca_verbs_qp_attr_open allocation failed");
        goto exit_error;
    }

exit_error:
    if (attr_ != nullptr) {
        if (attr_->open) delete attr_->open;
        free(attr_);
    }

    return DOCA_ERROR_INITIALIZATION;
}

doca_error_t doca_verbs_qp_attr_destroy(doca_verbs_qp_attr_t *qp_attr) {
    doca_error_t status = DOCA_SUCCESS;

    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to destroy qp_attr: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_destroy(qp_attr->sdk);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            qp_attr->sdk = nullptr;
            goto exit;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            status = DOCA_ERROR_UNEXPECTED;
            goto exit;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        status = DOCA_ERROR_INVALID_VALUE;
        goto exit;
    }

exit:
    if (qp_attr->open) delete qp_attr->open;
    memset(qp_attr, 0, sizeof(doca_verbs_qp_attr_t));
    free(qp_attr);

    return status;
}

doca_error_t doca_verbs_qp_attr_set_next_state(doca_verbs_qp_attr_t *qp_attr,
                                               enum doca_verbs_qp_state next_state) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set next_state: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_next_state(qp_attr->sdk, next_state);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->next_state = next_state;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_current_state(doca_verbs_qp_attr_t *qp_attr,
                                                  enum doca_verbs_qp_state current_state) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set current_state: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_current_state(qp_attr->sdk, current_state);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->current_state = current_state;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_get_current_state(doca_verbs_qp_attr_t *qp_attr,
                                                  enum doca_verbs_qp_state *current_state) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set current_state: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_get_current_state(qp_attr->sdk, current_state);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    *current_state = qp_attr->open->current_state;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_path_mtu(doca_verbs_qp_attr_t *qp_attr,
                                             enum doca_verbs_mtu_size path_mtu) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set path_mtu: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_path_mtu(qp_attr->sdk, path_mtu);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->path_mtu = path_mtu;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_rq_psn(doca_verbs_qp_attr_t *qp_attr, uint32_t rq_psn) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set rq_psn: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_rq_psn(qp_attr->sdk, rq_psn);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->rq_psn = rq_psn;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_sq_psn(doca_verbs_qp_attr_t *qp_attr, uint32_t sq_psn) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set sq_psn: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_sq_psn(qp_attr->sdk, sq_psn);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->sq_psn = sq_psn;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_dest_qp_num(doca_verbs_qp_attr_t *qp_attr,
                                                uint32_t dest_qp_num) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set dest_qp_num: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_dest_qp_num(qp_attr->sdk, dest_qp_num);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->dest_qp_num = dest_qp_num;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_allow_remote_write(doca_verbs_qp_attr_t *qp_attr,
                                                       int allow_remote_write) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set allow_remote_write: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err =
            doca_verbs_sdk_wrapper_qp_attr_set_allow_remote_write(qp_attr->sdk, allow_remote_write);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->allow_remote_write = allow_remote_write;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_allow_remote_read(doca_verbs_qp_attr_t *qp_attr,
                                                      int allow_remote_read) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set allow_remote_read: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err =
            doca_verbs_sdk_wrapper_qp_attr_set_allow_remote_read(qp_attr->sdk, allow_remote_read);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->allow_remote_read = allow_remote_read;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_atomic_mode(doca_verbs_qp_attr_t *qp_attr,
                                                enum doca_verbs_qp_atomic_mode atomic_mode) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set atomic_mode: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_atomic_mode(qp_attr->sdk, atomic_mode);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->atomic_mode = atomic_mode;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_pkey_index(doca_verbs_qp_attr_t *qp_attr, uint16_t pkey_index) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set pkey_index: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_pkey_index(qp_attr->sdk, pkey_index);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->pkey_index = pkey_index;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_port_num(doca_verbs_qp_attr_t *qp_attr, uint16_t port_num) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set port_num: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_port_num(qp_attr->sdk, port_num);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->port_num = port_num;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_ack_timeout(doca_verbs_qp_attr_t *qp_attr,
                                                uint16_t ack_timeout) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set ack_timeout: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_ack_timeout(qp_attr->sdk, ack_timeout);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->ack_timeout = ack_timeout;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_retry_cnt(doca_verbs_qp_attr_t *qp_attr, uint16_t retry_cnt) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set retry_cnt: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_retry_cnt(qp_attr->sdk, retry_cnt);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->retry_cnt = retry_cnt;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_rnr_retry(doca_verbs_qp_attr_t *qp_attr, uint16_t rnr_retry) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set rnr_retry: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_rnr_retry(qp_attr->sdk, rnr_retry);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->rnr_retry = rnr_retry;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_min_rnr_timer(doca_verbs_qp_attr_t *qp_attr,
                                                  uint16_t min_rnr_timer) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set min_rnr_timer: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_min_rnr_timer(qp_attr->sdk, min_rnr_timer);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->min_rnr_timer = min_rnr_timer;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_max_rd_atomic(doca_verbs_qp_attr_t *qp_attr,
                                                  uint8_t max_rd_atomic) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set max_rd_atomic: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_max_rd_atomic(qp_attr->sdk, max_rd_atomic);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (!doca_internal_utils_is_power_of_two(max_rd_atomic)) {
        DOCA_LOG(LOG_ERR,
                 "Failed to set max_rd_atomic (%d) as it is less than 1 or not a power of 2",
                 max_rd_atomic);
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->max_rd_atomic = max_rd_atomic;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_max_dest_rd_atomic(doca_verbs_qp_attr_t *qp_attr,
                                                       uint8_t max_dest_rd_atomic) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set max_dest_rd_atomic: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err =
            doca_verbs_sdk_wrapper_qp_attr_set_max_dest_rd_atomic(qp_attr->sdk, max_dest_rd_atomic);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (!doca_internal_utils_is_power_of_two(max_dest_rd_atomic)) {
        DOCA_LOG(LOG_ERR,
                 "Failed to set max_dest_rd_atomic (%d) as it is less than 1 or not a power of 2",
                 max_dest_rd_atomic);
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->max_dest_rd_atomic = max_dest_rd_atomic;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_lag_tx_port_affinity(doca_verbs_qp_attr_t *qp_attr,
                                                         uint8_t lag_tx_port_affinity) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set lag_tx_port_affinity: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_lag_tx_port_affinity(qp_attr->sdk,
                                                                           lag_tx_port_affinity);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->lag_tx_port_affinity = lag_tx_port_affinity;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_cc_group(doca_verbs_qp_attr_t *qp_attr,
                                             doca_verbs_cc_group_t *cc_group) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set cc_group: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (cc_group == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set cc_group: parameter cc_group is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_cc_group(qp_attr->sdk, cc_group);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
        DOCA_LOG(LOG_INFO, "QP CC group not available (SDK symbol or DOCA_SDK_LIB_PATH)", __func__);
        return DOCA_ERROR_NOT_SUPPORTED;
    }

    DOCA_LOG(LOG_INFO, "QP CC group attribute is SDK-only.", __func__);
    return DOCA_ERROR_NOT_SUPPORTED;
}

doca_error_t doca_verbs_qp_attr_set_counter_set_id(doca_verbs_qp_attr_t *qp_attr,
                                                   uint32_t counter_set_id) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set counter_set_id: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        DOCA_LOG(LOG_ERR, "DOCA SDK doesn't support this function", __func__);
        return DOCA_ERROR_NOT_SUPPORTED;
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_attr->open->counter_set_id = counter_set_id;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_attr_set_ah_attr(doca_verbs_qp_attr_t *qp_attr,
                                            doca_verbs_ah_attr_t *ah_attr) {
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set ah_attr: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_attr_set_ah_attr(qp_attr->sdk, ah_attr);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    memcpy(&qp_attr->open->ah_attr.gid, &ah_attr->open->gid, sizeof(struct doca_verbs_gid));
    qp_attr->open->ah_attr.addr_type = ah_attr->open->addr_type;
    qp_attr->open->ah_attr.dlid = ah_attr->open->dlid;
    qp_attr->open->ah_attr.sl = ah_attr->open->sl;
    qp_attr->open->ah_attr.sgid_index = ah_attr->open->sgid_index;
    qp_attr->open->ah_attr.static_rate = ah_attr->open->static_rate;
    qp_attr->open->ah_attr.hop_limit = ah_attr->open->hop_limit;
    qp_attr->open->ah_attr.traffic_class = ah_attr->open->traffic_class;
    qp_attr->open->ah_attr.is_global = ah_attr->open->is_global;
    qp_attr->open->ah_attr_enabled = true;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_ah_attr_create(doca_dev_t *net_dev, doca_verbs_ah_attr_t **ah_attr) {
    doca_verbs_ah_attr_t *attr_ = nullptr;

    if (ah_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to create ah_attr: parameter ah_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    attr_ = (doca_verbs_ah_attr_t *)calloc(1, sizeof(doca_verbs_ah_attr_t));
    if (attr_ == nullptr) {
        DOCA_LOG(LOG_ERR, "error in %s: failed to allocate memory for doca_verbs_ah_attr_t",
                 __func__);
        return DOCA_ERROR_NO_MEMORY;
    }

    /* Try with DOCA SDK first */
    auto err = doca_verbs_sdk_wrapper_ah_attr_create(net_dev, &(attr_->sdk));
    if (err == DOCA_SDK_WRAPPER_SUCCESS) {
        DOCA_LOG(LOG_INFO, "Use DOCA Verbs AH Attr SDK", __func__);
        attr_->type = DOCA_VERBS_SDK_LIB_TYPE_SDK;
        (*ah_attr) = attr_;
        return DOCA_SUCCESS;
    } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
        DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
        goto exit_error;
    }

    /* In case of DOCA_SDK_WRAPPER_NOT_FOUND or DOCA_SDK_WRAPPER_NOT_SUPPORTED, just rely on open
     * version */
    DOCA_LOG(LOG_INFO, "Use DOCA Verbs AH Attr open", __func__);

    attr_->type = DOCA_VERBS_SDK_LIB_TYPE_OPEN;

    try {
        attr_->open = new doca_verbs_ah_attr_open();
        DOCA_LOG(LOG_INFO, "doca_verbs_verbs_ah_open=%p was created", attr_);
        attr_->open->is_global = 1;
        (*ah_attr) = attr_;
        return DOCA_SUCCESS;
    } catch (...) {
        DOCA_LOG(LOG_ERR, "doca_verbs_verbs_ah_open allocation failed");
        goto exit_error;
    }

exit_error:
    if (attr_ != nullptr) {
        if (attr_->open) delete attr_->open;
        free(attr_);
    }

    return DOCA_ERROR_INITIALIZATION;
}

doca_error_t doca_verbs_ah_attr_destroy(doca_verbs_ah_attr_t *ah_attr) {
    doca_error_t status = DOCA_SUCCESS;

    if (ah_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to destroy ah_attr: parameter ah_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (ah_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_ah_attr_destroy(ah_attr->sdk);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            ah_attr->sdk = nullptr;
            goto exit;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            status = DOCA_ERROR_UNEXPECTED;
            goto exit;
        }
    }

    if (ah_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        status = DOCA_ERROR_INVALID_VALUE;
        goto exit;
    }

exit:
    if (ah_attr->open) delete ah_attr->open;
    memset(ah_attr, 0, sizeof(doca_verbs_ah_attr_t));
    free(ah_attr);

    return status;
}

doca_error_t doca_verbs_ah_attr_set_gid(doca_verbs_ah_attr_t *ah_attr, struct doca_verbs_gid gid) {
    if (ah_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set gid: parameter ah_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (ah_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_ah_attr_set_gid(ah_attr->sdk, gid);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (ah_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    ah_attr->open->gid = gid;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_ah_attr_set_addr_type(doca_verbs_ah_attr_t *ah_attr,
                                              enum doca_verbs_addr_type addr_type) {
    if (ah_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set addr_type: parameter ah_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (ah_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_ah_attr_set_addr_type(ah_attr->sdk, addr_type);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (ah_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs AH attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    ah_attr->open->addr_type = addr_type;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_ah_attr_set_dlid(doca_verbs_ah_attr_t *ah_attr, uint32_t dlid) {
    if (ah_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set dlid: parameter ah_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (ah_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_ah_attr_set_dlid(ah_attr->sdk, dlid);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (ah_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    ah_attr->open->dlid = dlid;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_ah_attr_set_sl(doca_verbs_ah_attr_t *ah_attr, uint8_t sl) {
    if (ah_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set sl: parameter ah_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (ah_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_ah_attr_set_sl(ah_attr->sdk, sl);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (ah_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    ah_attr->open->sl = sl;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_ah_attr_set_sgid_index(doca_verbs_ah_attr_t *ah_attr, uint8_t sgid_index) {
    if (ah_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set sgid_index: parameter ah_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (ah_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_ah_attr_set_sgid_index(ah_attr->sdk, sgid_index);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (ah_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    ah_attr->open->sgid_index = sgid_index;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_ah_attr_set_static_rate(doca_verbs_ah_attr_t *ah_attr,
                                                uint8_t static_rate) {
    if (ah_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set static_rate: parameter ah_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (ah_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_ah_attr_set_static_rate(ah_attr->sdk, static_rate);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (ah_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    ah_attr->open->static_rate = static_rate;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_ah_attr_set_hop_limit(doca_verbs_ah_attr_t *ah_attr, uint8_t hop_limit) {
    if (ah_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set hop_limit: parameter ah_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (ah_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_ah_attr_set_hop_limit(ah_attr->sdk, hop_limit);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (ah_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    ah_attr->open->hop_limit = hop_limit;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_ah_attr_set_traffic_class(doca_verbs_ah_attr_t *ah_attr,
                                                  uint8_t traffic_class) {
    if (ah_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set traffic_class: parameter ah_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (ah_attr->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_ah_attr_set_traffic_class(ah_attr->sdk, traffic_class);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (ah_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid DOCA Verbs QP attr open instance provided.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    ah_attr->open->traffic_class = traffic_class;

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_create(doca_dev_t *net_dev, doca_verbs_qp_init_attr_t *qp_init_attr,
                                  doca_verbs_qp_t **verbs_qp) {
    doca_verbs_qp_t *qp_ = nullptr;

    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to create qp: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_ = (doca_verbs_qp_t *)calloc(1, sizeof(doca_verbs_qp_t));
    if (qp_ == nullptr) {
        DOCA_LOG(LOG_ERR, "error in %s: failed to allocate memory for doca_verbs_qp_t", __func__);
        return DOCA_ERROR_NO_MEMORY;
    }

    /* Try with DOCA SDK first */
    auto err = doca_verbs_sdk_wrapper_qp_create(net_dev, qp_init_attr, &(qp_->sdk));
    if (err == DOCA_SDK_WRAPPER_SUCCESS) {
        DOCA_LOG(LOG_INFO, "Use DOCA Verbs qp SDK", __func__);
        qp_->type = DOCA_VERBS_SDK_LIB_TYPE_SDK;
        (*verbs_qp) = qp_;
        return DOCA_SUCCESS;
    } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
        DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
        goto exit_error;
    }

    /* In case of DOCA_SDK_WRAPPER_NOT_FOUND or DOCA_SDK_WRAPPER_NOT_SUPPORTED, just rely on open
     * version */
    DOCA_LOG(LOG_INFO, "Use DOCA Verbs qp open", __func__);

    qp_->type = DOCA_VERBS_SDK_LIB_TYPE_OPEN;

    try {
        qp_->open = new doca_verbs_qp_open(net_dev->open->get_ctx(), qp_init_attr->open);
        DOCA_LOG(LOG_INFO, "doca_verbs_qp_open=%p was created", qp_);
        (*verbs_qp) = qp_;
        return DOCA_SUCCESS;
    } catch (...) {
        DOCA_LOG(LOG_ERR, "doca_verbs_qp_open allocation failed");
        goto exit_error;
    }

exit_error:
    if (qp_ != nullptr) {
        if (qp_->open) delete qp_->open;
        free(qp_);
    }

    return DOCA_ERROR_INITIALIZATION;
}

doca_error_t doca_verbs_qp_destroy(doca_verbs_qp_t *verbs_qp) {
    doca_error_t status = DOCA_SUCCESS;

    if (verbs_qp == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to destroy verbs_qp: parameter verbs_qp is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (verbs_qp->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_destroy(verbs_qp->sdk);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            verbs_qp->sdk = nullptr;
            goto exit;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            status = DOCA_ERROR_UNEXPECTED;
            goto exit;
        }
    }

    if (verbs_qp->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        status = DOCA_ERROR_INVALID_VALUE;
        goto exit;
    }

    status = verbs_qp->open->destroy();
    if (status != DOCA_SUCCESS) {
        DOCA_LOG(LOG_ERR, "Failed to destroy qp.");
        goto exit;
    }

exit:
    if (verbs_qp->open) delete verbs_qp->open;
    memset(verbs_qp, 0, sizeof(doca_verbs_qp_t));
    free(verbs_qp);

    return status;
}

doca_error_t doca_verbs_qp_modify(doca_verbs_qp_t *verbs_qp, doca_verbs_qp_attr_t *qp_attr,
                                  int attr_mask) {
    if (verbs_qp == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to modify verbs_qp: parameter verbs_qp is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }
    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to modify verbs_qp: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (verbs_qp->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_modify(verbs_qp->sdk, qp_attr, attr_mask);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (verbs_qp->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (!verbs_qp->open->is_qp_attr_valid(qp_attr->open, attr_mask)) {
        DOCA_LOG(LOG_ERR, "Failed to modify verbs_qp: some QP attributes values are invalid");
        return DOCA_ERROR_INVALID_VALUE;
    }

    doca_verbs_qp_state current_state;
    doca_verbs_qp_state next_state;
    if (!(attr_mask & DOCA_VERBS_QP_ATTR_CURRENT_STATE))
        current_state = verbs_qp->open->get_current_state();
    else
        current_state = qp_attr->open->current_state;
    if (!(attr_mask & DOCA_VERBS_QP_ATTR_NEXT_STATE))
        next_state = current_state;
    else
        next_state = qp_attr->open->next_state;

    switch (next_state) {
        case DOCA_VERBS_QP_STATE_RST:
            return verbs_qp->open->qp2rst(qp_attr->open, attr_mask);
        case DOCA_VERBS_QP_STATE_INIT:
            if (current_state == DOCA_VERBS_QP_STATE_RST)
                return verbs_qp->open->rst2init(qp_attr->open, attr_mask);
            else if (current_state == DOCA_VERBS_QP_STATE_INIT)
                return verbs_qp->open->init2init(qp_attr->open, attr_mask);
            else
                goto invalid_input;
        case DOCA_VERBS_QP_STATE_RTR:
            if (current_state == DOCA_VERBS_QP_STATE_INIT)
                return verbs_qp->open->init2rtr(qp_attr->open, attr_mask);
            else
                goto invalid_input;
        case DOCA_VERBS_QP_STATE_RTS:
            if (current_state == DOCA_VERBS_QP_STATE_RTR)
                return verbs_qp->open->rtr2rts(qp_attr->open, attr_mask);
            else if (current_state == DOCA_VERBS_QP_STATE_RTS)
                return verbs_qp->open->rts2rts(qp_attr->open, attr_mask);
            else
                goto invalid_input;
        case DOCA_VERBS_QP_STATE_ERR:
            return verbs_qp->open->qp2err(qp_attr->open, attr_mask);
        default:
            DOCA_LOG(LOG_ERR, "Failed to modify verbs_qp: invalid next_state");
            return DOCA_ERROR_INVALID_VALUE;
    }

invalid_input:
    DOCA_LOG(LOG_ERR,
             "Failed to modify verbs_qp: invalid combination of current_state and next_state");
    return DOCA_ERROR_INVALID_VALUE;
}

doca_error_t doca_verbs_qp_query(doca_verbs_qp_t *verbs_qp, doca_verbs_qp_attr_t *qp_attr,
                                 doca_verbs_qp_init_attr_t *qp_init_attr, int *attr_mask) {
    if (verbs_qp == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to query verbs_qp: parameter verbs_qp is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to query verbs_qp: parameter qp_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to query verbs_qp: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (verbs_qp->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_query(verbs_qp->sdk, qp_attr, qp_init_attr, attr_mask);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (verbs_qp->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qp_init_attr->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    return verbs_qp->open->query_qp(qp_attr->open, qp_init_attr->open);
}

doca_error_t doca_verbs_qp_get_qpn(const doca_verbs_qp_t *verbs_qp, uint32_t *qpn) {
    if (verbs_qp == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get_qpn: parameter verbs_qp is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (qpn == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get_qpn: parameter qpn is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (verbs_qp->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_get_qpn(verbs_qp->sdk, qpn);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (verbs_qp->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    *qpn = verbs_qp->open->get_qpn();

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_get_dbr_addr(const doca_verbs_qp_t *verbs_qp, void **dbr_addr) {
    if (verbs_qp == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get_dbr_addr: parameter verbs_qp is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (dbr_addr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get_dbr_addr: parameter qpn is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (verbs_qp->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_get_dbr_addr(verbs_qp->sdk, dbr_addr);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (verbs_qp->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    *dbr_addr = verbs_qp->open->get_dbr_addr();

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_get_uar_addr(const doca_verbs_qp_t *verbs_qp, void **uar_addr) {
    if (verbs_qp == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get_uar_addr: parameter verbs_qp is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (uar_addr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get_uar_addr: parameter qpn is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (verbs_qp->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_get_uar_addr(verbs_qp->sdk, uar_addr);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (verbs_qp->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    *uar_addr = verbs_qp->open->get_uar_addr();

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_get_wq(const doca_verbs_qp_t *verbs_qp, void **sq_buf,
                                  uint32_t *sq_num_entries, void **rq_buf, uint32_t *rq_num_entries,
                                  uint32_t *rwqe_size_bytes) {
    if (verbs_qp == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get_wq: parameter verbs_qp is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (sq_buf == nullptr || sq_num_entries == nullptr || rq_buf == nullptr ||
        rq_num_entries == nullptr || rwqe_size_bytes == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get_wq: some input parameter is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    if (verbs_qp->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        auto err = doca_verbs_sdk_wrapper_qp_get_wq(verbs_qp->sdk, sq_buf, sq_num_entries, rq_buf,
                                                    rq_num_entries, rwqe_size_bytes);
        if (err == DOCA_SDK_WRAPPER_SUCCESS) {
            return DOCA_SUCCESS;
        } else if (err == DOCA_SDK_WRAPPER_API_ERROR) {
            DOCA_LOG(LOG_INFO, "DOCA SDK function returned an error", __func__);
            return DOCA_ERROR_UNEXPECTED;
        }
    }

    if (verbs_qp->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Invalid input parameters.");
        return DOCA_ERROR_INVALID_VALUE;
    }

    *sq_buf = verbs_qp->open->get_sq_buf();
    *rq_buf = verbs_qp->open->get_rq_buf();
    *sq_num_entries = verbs_qp->open->get_sq_size_wqebb();
    *rq_num_entries = verbs_qp->open->get_rq_size();
    *rwqe_size_bytes = verbs_qp->open->get_rcv_wqe_size();

    return DOCA_SUCCESS;
}

doca_error_t doca_verbs_qp_init_attr_set_srq(doca_verbs_qp_init_attr_t *qp_init_attr,
                                             struct doca_verbs_srq *srq) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set srq: parameter qp_init_attr is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }
    if (srq == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to set srq: parameter srq is NULL");
        return DOCA_ERROR_INVALID_VALUE;
    }

    qp_init_attr->open->srq = srq;

    return DOCA_SUCCESS;
}

struct doca_verbs_srq *doca_verbs_qp_init_attr_get_srq(
    const doca_verbs_qp_init_attr_t *qp_init_attr) {
    if (qp_init_attr == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get srq: parameter qp_init_attr is NULL");
        return nullptr;
    }

    return qp_init_attr->open->srq;
}

bool doca_verbs_qp_get_emulate_no_dbr_ext(const doca_verbs_qp_t *verbs_qp) {
    if (verbs_qp == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get emulate_no_dbr_ext: parameter verbs_qp is NULL");
        return false;
    }

    if (verbs_qp->type == DOCA_VERBS_SDK_LIB_TYPE_SDK) {
        DOCA_LOG(LOG_ERR, "Failed to get emulate_no_dbr_ext: not supported by DOCA SDK");
        return false;
    }

    if (verbs_qp->open == nullptr) {
        DOCA_LOG(LOG_ERR, "Failed to get emulate_no_dbr_ext: verbs_qp->open is NULL");
        return false;
    }

    return verbs_qp->open->get_emulate_no_dbr_ext();
}
