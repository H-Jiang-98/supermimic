"""Methods and policy versions supported by EIT tracking."""

from typing import Literal

EstimatorGroup = Literal["gt", "mean", "belief"]
PolicyVersion = Literal["v8", "v9"]
METHODS = ("gt", "mean", "belief")
POLICY_VERSIONS = ("v8", "v9")
