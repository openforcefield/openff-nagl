"""Config classes for defining optimizers"""

import typing

from pydantic import Field

from openff.nagl._base.base import ImmutableModel


class OptimizerConfig(ImmutableModel):
    """The configuration for the optimizer to use during training"""

    optimizer: typing.Literal["Adam"]
    learning_rate: float = Field(gt=0, allow_inf_nan=False)
