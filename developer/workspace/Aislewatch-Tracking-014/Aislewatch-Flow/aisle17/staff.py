"""In-memory policy and shadow-review fixtures. No I/O, notifications or escalation.

Only consume public-area product evidence reconciled by a trusted local
adapter. Roles, clip tokens, calibration provenance and training permissions
must be established by the caller. This module does not authenticate users.
"""
from dataclasses import dataclass
from math import sqrt
import re

from aisle16.placement16 import _number


def _token(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ValueError("Expected an opaque local token")
    return value


def _probability(value):
    p = _number(value)
    if not 0 <= p <= 1:
        raise ValueError("Invalid score")
    return p


def _money(cents):
    if type(cents) is not int or not 0 <= cents <= 10**9:
        raise ValueError("Expected nonnegative integer cents")
    return cents


_REQUIREMENTS = {
    "concealment": {"transfer", "personal_container", "separation"},
    "walkout": {"public_exit", "outward_crossing", "reentry_cleared", "unit_bound"},
    "checkout": {"unit_bound", "checkout_exit", "scanned"},
    "price": {"unit_bound", "scanned", "catalog_verified", "promotion_checked"},
    "fitting": {"public_entry", "public_exit", "inventory_audited", "inventory_difference"},
    "group": {"product_handoff", "workflow_audited", "workflow_difference"},
}
_REASONS = {
    "concealment": "Check the visible item transfer into a personal container.",
    "walkout": "Check the public exit event against the conflicting register line.",
    "checkout": "Check the scanned product against the conflicting register line.",
    "price": "Compare the product, register line and effective catalog price.",
    "fitting": "Reconcile the public boundary count with the inventory audit.",
    "group": "Check the observed product handoff against the workflow audit.",
}
_COMMON = {"linked", "visible"}
_CHECKOUT = {"self_checkout", "staffed_checkout"}
_UNCERTAIN = {"uncertain", "hidden", "disputed", "feed_incomplete", "reentry_pending"}
_ROUTINE = {"restock", "assistance", "store_transfer", "shelf_return", "phone",
            "personal_item", "bag_adjustment", "reentered", "ordinary_carry",
            "checkout_route", "promotion", "label_error", "authorized_workflow"}
_VOCAB = set.union(_COMMON, _CHECKOUT, _UNCERTAIN, _ROUTINE, {"basket_deposit"},
                   *_REQUIREMENTS.values())


def _scope(vertical, scenario):
    if vertical not in ("grocery", "apparel") or scenario not in _REQUIREMENTS:
        raise ValueError("Unsupported scenario or vertical")


@dataclass(frozen=True)
class Evidence:
    """One product-specific episode. No person IDs, media paths or free text."""
    episode: str
    unit: str
    sku: str
    clip: str
    seconds: float
    vertical: str
    scenario: str
    facts: frozenset
    raw_score: float
    expected_cents: int | None = None

    def __post_init__(self):
        for key in (self.episode, self.unit, self.sku, self.clip):
            _token(key)
        _scope(self.vertical, self.scenario)
        if _number(self.seconds) < 0:
            raise ValueError("Invalid observation time")
        if type(self.facts) is not frozenset or self.facts - _VOCAB:
            raise ValueError("Unrecognized or private evidence")
        _probability(self.raw_score)
        if self.expected_cents is not None:
            _money(self.expected_cents)


class Register:
    """Local, authorized unit-level snapshot. Any new line invalidates finality."""
    def __init__(self):
        self._lines = {}
        self._ready = False

    def status(self, *, authorized, complete):
        self._ready = authorized is True and complete is True

    def ingest(self, line, unit, sku, action, cents=None):
        for key in (line, unit, sku):
            _token(key)
        if action == "sale":
            _money(cents)
        elif action not in ("void", "return") or cents is not None:
            raise ValueError("Invalid finalized line update")
        old = self._lines.get(line)
        if old:
            prior_unit, prior_sku, events = old
            if (prior_unit, prior_sku) != (unit, sku) or (
                    action in events and events[action] != cents):
                self._ready = False
                raise ValueError("Line alias or inconsistent replay")
            if action in events:
                return False
        else:
            if len(self._lines) >= 10000:
                raise OverflowError("Session register limit")
            events = {}
        self._ready = False
        events[action] = cents
        self._lines[line] = unit, sku, events
        return True

    def active(self, unit):
        """Absent, multiple or unreconciled lines cannot corroborate a review."""
        if not self._ready:
            return None
        live = [(sku, actions["sale"]) for u, sku, actions in self._lines.values()
                if unit == u and actions.keys() == {"sale"}]
        return live[0] if len(live) == 1 else None


@dataclass(frozen=True)
class Decision:
    outcome: str
    reason: str


def assess(row, register=None):
    """Apply the evidence policy independently of raw or calibrated scores."""
    facts, scenario = row.facts, row.scenario
    if facts & _UNCERTAIN or not _COMMON.issubset(facts):
        return Decision("unresolved", "Missing or disputed item evidence.")
    if facts & _ROUTINE or ("basket_deposit" in facts and scenario in {
            "concealment", "group", "fitting"}):
        return Decision("routine", "Routine or resolved episode.")
    if not _REQUIREMENTS[scenario].issubset(facts):
        return Decision("unresolved", "Missing corroboration for this scenario.")
    if scenario == "checkout" and len(facts & _CHECKOUT) != 1:
        return Decision("unresolved", "Ambiguous checkout context.")
    if scenario in {"walkout", "checkout", "price"}:
        line = register.active(row.unit) if register is not None else None
        if not line:
            return Decision("unresolved", "No unique authorized active unit line.")
        sku, cents = line
        if sku == row.sku:
            if scenario == "price" and row.expected_cents is None:
                return Decision("unresolved", "Missing effective price.")
            if scenario != "price" or row.expected_cents == cents:
                return Decision("routine", "Register evidence reconciled.")
    return Decision("candidate", _REASONS[scenario])


@dataclass(frozen=True)
class Label:
    """Externally adjudicated, permissioned calibration episode only."""
    episode: str
    split: str
    raw_score: float
    useful: bool


def _bin(score):
    return min(4, int(_probability(score)*5))


@dataclass(frozen=True)
class Calibration:
    """Five predeclared frequency bins, fitted per vertical and scenario."""
    vertical: str
    scenario: str
    bins: tuple

    @classmethod
    def fit(cls, vertical, scenario, rows):
        _scope(vertical, scenario)
        counts = [[0, 0] for _ in range(5)]
        seen = set()
        for row in rows:
            key = _token(row.episode)
            if row.split != "calibration" or key in seen or type(row.useful) is not bool:
                raise ValueError("Duplicate or invalid calibration record")
            seen.add(key)
            record = counts[_bin(row.raw_score)]
            record[0] += int(row.useful)
            record[1] += 1
        return cls(vertical, scenario, tuple(tuple(r) for r in counts))

    def estimate(self, score):
        positives = sum(k for k,n in self.bins)
        if not 0 < positives < sum(n for k,n in self.bins):
            return None
        yes, n = self.bins[_bin(score)]
        if n < 25:
            return None
        # Display ordinary two-sided Wilson uncertainty for local review.
        # This interval cannot replace the release evaluator's cluster bounds.
        p, z = yes/n, 1.959963984540054
        d = 1+z*z/n
        mid = (p+z*z/(2*n))/d
        width = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/d
        return p, max(0., mid-width), min(1., mid+width)


@dataclass(frozen=True)
class Card:
    episode: str
    clip: str
    seconds: float
    vertical: str
    scenario: str
    reason: str
    facts: tuple
    score: float
    lower: float
    upper: float


@dataclass(frozen=True)
class Review:
    episode: str
    action: str
    label: str
    role: str


def _require(role, *, owner=False):
    if role not in (("owner",) if owner else ("owner", "manager", "staff")):
        raise PermissionError("Requires a local authorized role")


class Queue:
    """One short local session, no active transport or automatic escalation."""
    def __init__(self, models=(), *, partition="development"):
        if partition not in ("train", "development", "calibration", "test", "shadow"):
            raise ValueError("Unknown partition")
        self._partition = partition
        self._models = {}
        self._cards = {}
        self._resolved = set()
        self._history = []
        for model in models:
            key = model.vertical, model.scenario
            _scope(*key)
            if key in self._models:
                raise ValueError("Duplicate calibration scope")
            self._models[key] = model

    def submit(self, row, register=None):
        decision = assess(row, register)
        if decision.outcome != "candidate":
            if decision.outcome == "routine" and row.episode in self._cards:
                self._resolved.add(row.episode)
            return decision
        if row.episode in self._cards:
            return Decision("duplicate", "One review per product episode.")
        model = self._models.get((row.vertical, row.scenario))
        estimate = model.estimate(row.raw_score) if model else None
        if estimate is None:
            return Decision("uncalibrated", "Insufficient matching calibration data.")
        if estimate[0] < .8:
            return Decision("withheld", "Below the initial research threshold.")
        if len(self._cards) >= 2000:
            raise OverflowError("Session review limit")
        self._cards[row.episode] = Card(row.episode, row.clip, row.seconds,
                                        row.vertical, row.scenario, decision.reason,
                                        tuple(sorted(row.facts)), *estimate)
        return Decision("shadow", decision.reason)

    def cards(self, role):
        """All original cards, including those no longer awaiting review."""
        _require(role)
        return tuple(self._cards.values())

    def pending(self, role):
        return tuple(c for c in self.cards(role) if c.episode not in self._resolved)

    def feedback(self, role, episode, action, *, label=None):
        _require(role)
        _token(episode)
        if action in {"quiet", "missed"}:
            if episode in self._cards:
                raise ValueError("Use the proposed card for this episode")
        elif action not in {"confirmed", "rejected", "corrected"} or episode not in self._cards:
            raise ValueError("Unknown card or review outcome")
        if action == "corrected":
            if label not in {"routine", "useful", "unclear"}:
                raise ValueError("Correction requires an explicit human label")
        elif label is not None:
            raise ValueError("Do not attach a correction to a different action")
        else:
            label = "useful" if action in {"confirmed", "missed"} else "routine"
        if len(self._history) >= 10000:
            raise OverflowError("Session feedback limit")
        self._history.append(Review(episode, action, label, role))
        if episode in self._cards:
            self._resolved.add(episode)

    def history(self, role):
        _require(role)
        return tuple(self._history)

    def training(self, role, version, *, permitted):
        """Export reviewed labels for a manual queue. No training is started."""
        _require(role, owner=True)
        _token(version)
        if self._partition != "train":
            return ()
        if not isinstance(permitted, (set, frozenset)):
            raise ValueError("Expected explicit authorized episode tokens")
        for key in permitted:
            _token(key)
        latest = {r.episode:r for r in self._history}
        return tuple((version, key, review.label) for key, review in latest.items()
                     if key in permitted and review.label != "unclear")
