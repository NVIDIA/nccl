# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import gc
import weakref

import numpy as np

from nccl.bindings import nccl as bindings
from nccl.core import Communicator


def test_host_immediate_scalar_lifetime(monkeypatch):
    def create(ptr, dtype, residence, comm):
        assert residence == bindings.ScalarResidence.HostImmediate
        assert ctypes.c_float.from_address(ptr).value == 2.0
        return 17

    monkeypatch.setattr(bindings, "red_op_create_pre_mul_sum", create)
    comm = Communicator(ptr=1)
    scales = np.arange(4, dtype=np.float32)
    ref = weakref.ref(scales)
    op = comm.create_pre_mul_sum(scales[2:3])
    del scales
    gc.collect()

    assert ref() is None
    assert int(op) == 17
