# Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Compatibility entry points. Staged INT8 attention is shared with earlier GPUs."""
from ..grouped import attention, available, scale_sinks_, staged_sinks
from ..padding import repeated_fused

__all__ = ["attention", "available", "scale_sinks_", "staged_sinks", "repeated_fused"]
