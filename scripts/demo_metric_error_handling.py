"""Offline check: metric failures are reported explicitly, never as 0.0."""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Allow running from the repository root or from the scripts/ folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ragas_evaluator as r  # noqa: E402


class Ok:
    async def single_turn_ascore(self, sample):
        return 0.5


class GenuineZero:
    async def single_turn_ascore(self, sample):
        return 0.0


class Boom:
    async def single_turn_ascore(self, sample):
        raise RuntimeError("simulated metric failure")


class ReturnsNone:
    async def single_turn_ascore(self, sample):
        return None


class NonNumeric:
    async def single_turn_ascore(self, sample):
        return "not-a-number"


class NaN:
    async def single_turn_ascore(self, sample):
        return float("nan")


class Infinity:
    async def single_turn_ascore(self, sample):
        return float("inf")


metrics = [
    ("ok", Ok()),
    ("zero", GenuineZero()),
    ("boom", Boom()),
    ("none", ReturnsNone()),
    ("bad", NonNumeric()),
    ("nan", NaN()),
    ("inf", Infinity()),
]
scores, errors = r._run_async(r._score_metrics(metrics, object()))
print("scores:", scores)
print("errors:", errors)

assert scores == {"ok": 0.5, "zero": 0.0}, scores
assert set(errors) == {"boom", "none", "bad", "nan", "inf"}, errors
assert "RuntimeError" in errors["boom"] and "simulated" in errors["boom"]
assert "None" in errors["none"]
assert "non-numeric" in errors["bad"]
assert "non-finite" in errors["nan"] and "non-finite" in errors["inf"]
print("RESULT: PASS - failures are explicit; genuine 0.0 is preserved")
