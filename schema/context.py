"""Reference Python implementation of the SimNet QQ feature record and context builder.

This mirrors `Queue::make_input_data` / `Queue::update_fetch_cycle` in
`sim/simulator_qq.cpp` and is the Python half of the Python<->C++ parity contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Sequence

from .generated import schema as S


@dataclass
class InstructionRecord:
    """One 50-float feature record plus the raw fields needed at context-build time."""

    features: List[float] = field(default_factory=lambda: [0.0] * S.TD_SIZE)
    pc: int = 0
    is_addr: int = 0
    addr: int = 0
    addr_end: int = 0
    iwalk_addr: List[int] = field(default_factory=lambda: [0, 0, 0])
    dwalk_addr: List[int] = field(default_factory=lambda: [0, 0, 0])

    def __post_init__(self) -> None:
        if len(self.features) != S.TD_SIZE:
            raise ValueError(
                f"record must have {S.TD_SIZE} features, got {len(self.features)}"
            )
        if len(self.iwalk_addr) != 3 or len(self.dwalk_addr) != 3:
            raise ValueError("iwalk_addr and dwalk_addr must have 3 entries")

    def copy(self) -> "InstructionRecord":
        return InstructionRecord(
            features=list(self.features),
            pc=self.pc,
            is_addr=self.is_addr,
            addr=self.addr,
            addr_end=self.addr_end,
            iwalk_addr=list(self.iwalk_addr),
            dwalk_addr=list(self.dwalk_addr),
        )

    def to_dict(self) -> dict:
        data = {"features": list(self.features)}
        for idx, name in enumerate(S.LATENCY_OUTPUTS):
            data[f"label_{name}"] = self.features[idx]
        return data

    def encode_vector(self) -> List[float]:
        """Flatten to the canonical parity fixture format (50 features + 10 tail fields)."""
        return (
            [float(v) for v in self.features]
            + [float(self.pc), float(self.is_addr), float(self.addr), float(self.addr_end)]
            + [float(v) for v in self.iwalk_addr]
            + [float(v) for v in self.dwalk_addr]
        )

    @classmethod
    def decode_vector(cls, values: Sequence[float]) -> "InstructionRecord":
        if len(values) != S.TD_SIZE + 10:
            raise ValueError(f"expected {S.TD_SIZE + 10} values, got {len(values)}")
        v = [float(x) for x in values]
        return cls(
            features=v[: S.TD_SIZE],
            pc=int(v[S.TD_SIZE]),
            is_addr=int(v[S.TD_SIZE + 1]),
            addr=int(v[S.TD_SIZE + 2]),
            addr_end=int(v[S.TD_SIZE + 3]),
            iwalk_addr=[int(v[S.TD_SIZE + 4 + i]) for i in range(3)],
            dwalk_addr=[int(v[S.TD_SIZE + 7 + i]) for i in range(3)],
        )


def _line(addr: int) -> int:
    return addr & ~0x3F


def _update_conflict_bits(old: InstructionRecord, new: InstructionRecord) -> None:
    f = old.features
    f[S.ICACHE_LINE_CONFLICT] = 1.0 if old.pc == new.pc else 0.0
    iconflict = 0
    for j in range(3):
        if old.iwalk_addr[j] != 0 and old.iwalk_addr[j] == new.iwalk_addr[j]:
            iconflict += 1
    f[S.ICACHE_PAGE_CONFLICT] = float(iconflict)
    f[S.DCACHE_ADDR_CONFLICT] = (
        1.0
        if (
            new.is_addr
            and old.is_addr
            and new.addr_end >= old.addr
            and new.addr <= old.addr_end
        )
        else 0.0
    )
    f[S.DCACHE_LINE_CONFLICT] = (
        1.0
        if (
            new.is_addr
            and old.is_addr
            and _line(new.addr) == _line(old.addr)
        )
        else 0.0
    )
    dconflict = 0
    if new.is_addr and old.is_addr:
        for j in range(3):
            if old.dwalk_addr[j] != 0 and old.dwalk_addr[j] == new.dwalk_addr[j]:
                dconflict += 1
    f[S.DCACHE_PAGE_CONFLICT] = float(dconflict)


def build_context(
    rob: Sequence[InstructionRecord],
    sq: Sequence[InstructionRecord],
    fetch_delta: float = 0.0,
) -> List[float]:
    """Build the flat ML input vector (ML_SIZE floats) the simulator feeds to the model.

    rob / sq are ordered oldest -> newest; rob[-1] is the newly fetched instruction.
    """
    if len(rob) > S.ROB_SIZE:
        raise ValueError(f"rob has {len(rob)} entries, max {S.ROB_SIZE}")
    if len(sq) > S.SQ_SIZE:
        raise ValueError(f"sq has {len(sq)} entries, max {S.SQ_SIZE}")

    rob_c = [r.copy() for r in rob]
    sq_c = [r.copy() for r in sq]

    # update_fetch_cycle: add fetch_delta to existing entries' fetch latency.
    if fetch_delta:
        for r in rob_c[:-1]:
            r.features[S.FETCH_LATENCY] += fetch_delta
        for r in sq_c:
            r.features[S.FETCH_LATENCY] += fetch_delta

    out = [0.0] * S.ML_SIZE
    if not rob_c:
        return out

    new = rob_c[-1]
    rows: List[List[float]] = []

    # New instruction at slot 0.
    rows.append(list(new.features))

    # Older ROB entries, newest -> oldest.
    for old in reversed(rob_c[:-1]):
        _update_conflict_bits(old, new)
        rows.append(list(old.features))

    # SQ entries, newest -> oldest.
    for old in reversed(sq_c):
        _update_conflict_bits(old, new)
        rows.append(list(old.features))

    for row_idx, row in enumerate(rows):
        if row_idx >= S.CONTEXT_SIZE:
            break
        base = row_idx * S.TD_SIZE
        out[base : base + S.TD_SIZE] = row
    return out


def make_label_probs(classes: Iterable[int], num_outputs: int = 3) -> List[List[float]]:
    """Helper returning one-hot class probabilities for metadata examples."""
    result = []
    for i, cls in enumerate(classes):
        if i >= num_outputs:
            break
        row = [0.0] * S.NUM_CLASSES
        row[int(cls) % S.NUM_CLASSES] = 1.0
        result.append(row)
    return result
