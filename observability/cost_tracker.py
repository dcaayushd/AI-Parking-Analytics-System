from dataclasses import dataclass


@dataclass
class CostLineItem:
    category: str
    units: float
    unit_cost: float

    @property
    def total(self) -> float:
        return self.units * self.unit_cost


class CostTracker:
    def __init__(self) -> None:
        self._items: list[CostLineItem] = []

    def add(self, category: str, units: float, unit_cost: float) -> None:
        self._items.append(CostLineItem(category, units, unit_cost))

    def total(self) -> float:
        return sum(item.total for item in self._items)

    def breakdown(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for item in self._items:
            totals[item.category] = totals.get(item.category, 0.0) + item.total
        return totals
