#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

from .build import MODEL_REGISTRY, build_model  # noqa
from .custom_video_model_builder import *  # noqa
from .ptv_model_builder import (
    PTVCSN,
    PTVX3D,
    PTVR2plus1D,
    PTVResNet,
    PTVSlowFast,
)  # noqa
from .video_model_builder import ResNet, SlowFast  # noqa
from .uniformer import Uniformer  # noqa
from .video_swin import VideoSwinTiny  # noqa
from .uniformer_light import Uniformer_light  # noqa
from .uniformer_light_fp32 import Uniformer_light_fp32  # noqa
from .uniformer_light_ls_fp32 import Uniformer_light_ls_fp32  # noqa
from .uniformer_agent_stage3 import UniformerAgentStage3  # noqa
from .uniformer_asym_stage3 import UniformerAsymStage3  # noqa
from .uniformer_cgtd import UniformerDCGTDA, UniformerDCGTDC  # noqa
from .uniformer_plainffn import UniformerDPlain560, UniformerDPlain960  # noqa
