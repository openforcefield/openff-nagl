import math

import pytest
from pydantic import ValidationError

from openff.nagl.config.optimizer import OptimizerConfig


class TestOptimizerConfig:
    def test_valid_learning_rate(self):
        config = OptimizerConfig(optimizer="Adam", learning_rate=0.001)
        assert config.optimizer == "Adam"
        assert config.learning_rate == pytest.approx(0.001)

    @pytest.mark.parametrize(
        "learning_rate",
        [0, 0.0, -1, -0.001, math.nan, math.inf, -math.inf],
    )
    def test_invalid_learning_rate(self, learning_rate):
        with pytest.raises(ValidationError):
            OptimizerConfig(optimizer="Adam", learning_rate=learning_rate)
