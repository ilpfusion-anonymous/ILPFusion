"""Tensor names at the GraphDef/interchange boundary."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class TensorName:
    node: str
    port: int = 0

    def __str__(self):
        return "%s:%d" % (self.node, self.port)


def tensor_name(value, explicit=False):
    if not isinstance(value, str) or not value or value.startswith("^"):
        raise ValueError("expected a data tensor name, got %r" % value)
    parts = value.split(":")
    if len(parts) == 1 and not explicit:
        parts.append("0")
    if (len(parts) != 2 or not re.fullmatch(r"[A-Za-z0-9.][A-Za-z0-9_.\-/]*", parts[0])
            or not re.fullmatch(r"0|[1-9][0-9]*", parts[1])):
        raise ValueError("invalid tensor name (explicit output port required): " + value)
    return TensorName(parts[0], int(parts[1]))
