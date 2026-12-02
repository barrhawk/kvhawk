"""Non-Parametric Test-Time RL Bandit Router in `.kvlayer` Space (KVHawk v0.4.1, Zero-PyTorch).

Implements test-time experience page routing without any LLM weight updates
(cf. Avalon-M1 arXiv:2611.32539), updating selection priors strictly from dense
(β, α) verifier rewards over Tier-2 `.kvlayer` experience pages:

- ``ucb1``: Deterministic upper-confidence-bound exploration/exploitation.
- ``discounted_thompson``: Discounted Thompson Sampling (Beta posterior with lazy
  O(1) geometric decay ``discount_gamma``) handling both stationary and non-stationary
  verifier reward regimes.
- Lightweight ``context_bucket`` keying (e.g., C domain / compiler error class).
- Deterministic seedable RNG, exact JSON save/load (including RNG state), and O(1)
  arm reset / deletion / unlearning.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .mmap_store import safe_replace

BANDIT_ROUTER_SCHEMA = "kvhawk.bandit_router/v1"
SUPPORTED_POLICIES = ("ucb1", "discounted_thompson")


def verifier_reward_from_verdict(
    *,
    forbid_unsafe_ok: bool,
    cargo_check_ok: bool,
    diff_passed: int,
    diff_total: int,
    clippy_ok: bool,
    alpha_promoted: bool = False,
) -> float:
    """Convert dense (β, α) verifier signals into a strictly monotonic `[0.0, 1.0]` bandit reward."""
    if not forbid_unsafe_ok:
        return 0.0
    if not cargo_check_ok:
        return 0.05
    if alpha_promoted:
        return 1.0
    if diff_total <= 0:
        return 0.16 if clippy_ok else 0.15
    passed = max(0, min(int(diff_passed), int(diff_total)))
    if passed == diff_total:
        return 1.0 if clippy_ok else 0.90
    step = 0.75 / float(diff_total)
    base = 0.15 + step * float(passed)
    clippy_bonus = (0.25 * step) if clippy_ok else 0.0
    return round(min(0.899999999, base + clippy_bonus), 9)


@dataclass
class BanditArmState:
    """Per-page bandit statistics inside a context bucket."""

    page_id: str
    pulls: int = 0
    reward_sum: float = 0.0
    discounted_successes: float = 0.0
    discounted_failures: float = 0.0
    last_step: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def empirical_mean(self) -> float:
        return (self.reward_sum / self.pulls) if self.pulls > 0 else 0.0

    def effective_alpha_beta(
        self,
        *,
        current_step: int,
        discount_gamma: float,
        prior_alpha: float,
        prior_beta: float,
    ) -> tuple[float, float]:
        elapsed = max(0, int(current_step) - int(self.last_step))
        decay = 1.0 if (elapsed == 0 or discount_gamma >= 1.0) else (discount_gamma**elapsed)
        alpha = prior_alpha + self.discounted_successes * decay
        beta = prior_beta + self.discounted_failures * decay
        return alpha, beta

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "pulls": int(self.pulls),
            "reward_sum": float(self.reward_sum),
            "discounted_successes": float(self.discounted_successes),
            "discounted_failures": float(self.discounted_failures),
            "last_step": int(self.last_step),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BanditArmState:
        if not isinstance(data, Mapping):
            raise ValueError("BanditArmState data must be a mapping")
        pid = str(data.get("page_id") or "").strip()
        if not pid:
            raise ValueError("BanditArmState requires a non-empty 'page_id'")
        pulls = int(data.get("pulls", 0))
        reward_sum = float(data.get("reward_sum", 0.0))
        disc_succ = float(data.get("discounted_successes", 0.0))
        disc_fail = float(data.get("discounted_failures", 0.0))
        last_step = int(data.get("last_step", 0))
        if pulls < 0 or last_step < 0:
            raise ValueError(f"BanditArmState {pid!r} has negative pulls/last_step")
        if any(math.isnan(x) or math.isinf(x) for x in (reward_sum, disc_succ, disc_fail)):
            raise ValueError(f"BanditArmState {pid!r} has non-finite statistics")
        if disc_succ < 0.0 or disc_fail < 0.0:
            raise ValueError(f"BanditArmState {pid!r} has negative discounted counts")
        return cls(
            page_id=pid,
            pulls=pulls,
            reward_sum=reward_sum,
            discounted_successes=disc_succ,
            discounted_failures=disc_fail,
            last_step=last_step,
            metadata=dict(data.get("metadata") or {}),
        )


class KVLayerBanditRouter:
    """Non-parametric contextual bandit router over Tier-2 `.kvlayer` experience pages."""

    def __init__(
        self,
        policy: str = "discounted_thompson",
        *,
        seed: int = 0,
        ucb_c: float = math.sqrt(2.0),
        discount_gamma: float = 0.95,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
    ) -> None:
        pol = str(policy or "").strip().lower()
        if pol not in SUPPORTED_POLICIES:
            raise ValueError(f"Unsupported policy {policy!r}; expected one of {SUPPORTED_POLICIES}")
        if not (0.0 < float(discount_gamma) <= 1.0):
            raise ValueError(f"discount_gamma must be in (0, 1], got {discount_gamma}")
        if float(ucb_c) < 0.0:
            raise ValueError(f"ucb_c must be >= 0, got {ucb_c}")
        if float(prior_alpha) <= 0.0 or float(prior_beta) <= 0.0:
            raise ValueError("prior_alpha and prior_beta must be > 0")

        self.policy = pol
        self.seed = int(seed)
        self.ucb_c = float(ucb_c)
        self.discount_gamma = float(discount_gamma)
        self.prior_alpha = float(prior_alpha)
        self.prior_beta = float(prior_beta)

        self._rng = random.Random(self.seed)
        self._buckets: dict[str, dict[str, BanditArmState]] = {}
        self._bucket_steps: dict[str, int] = {}
        self._page_to_buckets: dict[str, set[str]] = {}
        self._total_updates: int = 0

    @staticmethod
    def _norm_bucket(context_bucket: str | None) -> str:
        b = str(context_bucket or "default").strip()
        return b or "default"

    @staticmethod
    def _norm_page_id(page_id: str) -> str:
        pid = str(page_id or "").strip()
        if not pid:
            raise ValueError("page_id must be non-empty")
        return pid

    def _ensure_arm(
        self,
        page_id: str,
        context_bucket: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> BanditArmState:
        b_key = self._norm_bucket(context_bucket)
        pid = self._norm_page_id(page_id)
        arms = self._buckets.setdefault(b_key, {})
        self._bucket_steps.setdefault(b_key, 0)
        if pid not in arms:
            arms[pid] = BanditArmState(
                page_id=pid,
                last_step=self._bucket_steps[b_key],
                metadata=dict(metadata or {}),
            )
            self._page_to_buckets.setdefault(pid, set()).add(b_key)
        elif metadata:
            arms[pid].metadata.update(metadata)
        return arms[pid]

    def register_page(
        self,
        page_id: str,
        *,
        context_bucket: str = "default",
        metadata: Mapping[str, Any] | None = None,
    ) -> BanditArmState:
        """Register a `.kvlayer` experience page in the given context bucket."""
        return self._ensure_arm(page_id, context_bucket, metadata=metadata)

    def _score_arm(self, arm: BanditArmState, bucket_step: int, total_bucket_pulls: int) -> float:
        if self.policy == "ucb1":
            if arm.pulls == 0:
                return float("inf")
            bonus = self.ucb_c * math.sqrt(math.log(max(total_bucket_pulls, 1)) / float(arm.pulls))
            return arm.empirical_mean + bonus

        # discounted_thompson
        alpha, beta = arm.effective_alpha_beta(
            current_step=bucket_step,
            discount_gamma=self.discount_gamma,
            prior_alpha=self.prior_alpha,
            prior_beta=self.prior_beta,
        )
        return float(self._rng.betavariate(alpha, beta))

    def select_top_k(
        self,
        k: int,
        candidate_pages: Sequence[str] | None = None,
        *,
        context_bucket: str = "default",
    ) -> list[str]:
        """Rank and select top-K `.kvlayer` experience pages under the active bandit policy."""
        k_int = int(k)
        if k_int < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        b_key = self._norm_bucket(context_bucket)
        arms = self._buckets.setdefault(b_key, {})
        bucket_step = self._bucket_steps.setdefault(b_key, 0)

        if candidate_pages is not None:
            # Deduplicate while preserving deterministic caller order
            cand_ids = list(dict.fromkeys(self._norm_page_id(p) for p in candidate_pages))
            if not cand_ids:
                raise ValueError("candidate_pages cannot be empty")
            for pid in cand_ids:
                if pid not in arms:
                    self._ensure_arm(pid, b_key)
        else:
            cand_ids = list(arms.keys())
            if not cand_ids:
                raise ValueError(f"No pages registered in context bucket {b_key!r}")

        total_pulls = sum(arms[pid].pulls for pid in cand_ids)
        scored: list[tuple[float, float, str]] = []
        for pid in cand_ids:
            arm = arms[pid]
            val = self._score_arm(arm, bucket_step, total_pulls)
            tie_break = self._rng.random()
            scored.append((val, tie_break, pid))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [pid for _, _, pid in scored[:k_int]]

    def select_page(
        self,
        candidate_pages: Sequence[str] | None = None,
        *,
        context_bucket: str = "default",
    ) -> str:
        """Select a single `.kvlayer` experience page under the active bandit policy."""
        return self.select_top_k(1, candidate_pages=candidate_pages, context_bucket=context_bucket)[0]

    def update(
        self,
        page_id: str,
        reward: float,
        *,
        context_bucket: str = "default",
        metadata: Mapping[str, Any] | None = None,
    ) -> BanditArmState:
        """Update selection priors strictly from a bounded `[0.0, 1.0]` verifier reward (0 weight updates)."""
        r = float(reward)
        if math.isnan(r) or math.isinf(r):
            raise ValueError(f"Reward must be finite, got {reward!r}")
        r = max(0.0, min(1.0, r))

        b_key = self._norm_bucket(context_bucket)
        arm = self._ensure_arm(page_id, b_key, metadata=metadata)
        prev_step = self._bucket_steps.get(b_key, 0)
        new_step = prev_step + 1
        self._bucket_steps[b_key] = new_step

        elapsed = max(0, new_step - arm.last_step)
        decay = 1.0 if (elapsed == 0 or self.discount_gamma >= 1.0) else (self.discount_gamma**elapsed)
        arm.discounted_successes = arm.discounted_successes * decay + r
        arm.discounted_failures = arm.discounted_failures * decay + (1.0 - r)
        arm.last_step = new_step
        arm.pulls += 1
        arm.reward_sum += r
        self._total_updates += 1
        return arm

    def reset_page(self, page_id: str, *, context_bucket: str | None = None) -> bool:
        """O(1) reset of a page arm's statistics back to its uninformative prior."""
        pid = self._norm_page_id(page_id)
        if context_bucket is not None:
            b_key = self._norm_bucket(context_bucket)
            arms = self._buckets.get(b_key)
            if not arms or pid not in arms:
                return False
            old_meta = dict(arms[pid].metadata)
            arms[pid] = BanditArmState(
                page_id=pid,
                last_step=self._bucket_steps.get(b_key, 0),
                metadata=old_meta,
            )
            return True

        buckets = self._page_to_buckets.get(pid)
        if not buckets:
            return False
        changed = False
        for b_key in list(buckets):
            arms = self._buckets.get(b_key)
            if arms and pid in arms:
                old_meta = dict(arms[pid].metadata)
                arms[pid] = BanditArmState(
                    page_id=pid,
                    last_step=self._bucket_steps.get(b_key, 0),
                    metadata=old_meta,
                )
                changed = True
        return changed

    def delete_page(self, page_id: str, *, context_bucket: str | None = None) -> bool:
        """O(1) deletion/unlearning of a `.kvlayer` experience page arm."""
        pid = self._norm_page_id(page_id)
        if context_bucket is not None:
            b_key = self._norm_bucket(context_bucket)
            arms = self._buckets.get(b_key)
            if not arms or pid not in arms:
                return False
            del arms[pid]
            if pid in self._page_to_buckets:
                self._page_to_buckets[pid].discard(b_key)
                if not self._page_to_buckets[pid]:
                    del self._page_to_buckets[pid]
            return True

        buckets = self._page_to_buckets.pop(pid, None)
        if not buckets:
            return False
        removed = False
        for b_key in buckets:
            arms = self._buckets.get(b_key)
            if arms and pid in arms:
                del arms[pid]
                removed = True
        return removed

    def unlearn_page(self, page_id: str, *, context_bucket: str | None = None) -> bool:
        """Alias for O(1) `delete_page` (instant non-parametric unlearning)."""
        return self.delete_page(page_id, context_bucket=context_bucket)

    def list_pages(self, *, context_bucket: str = "default") -> list[str]:
        b_key = self._norm_bucket(context_bucket)
        return list(self._buckets.get(b_key, {}).keys())

    def stats(self, *, context_bucket: str | None = None) -> dict[str, Any]:
        if context_bucket is not None:
            b_key = self._norm_bucket(context_bucket)
            step = self._bucket_steps.get(b_key, 0)
            arms_out: dict[str, Any] = {}
            for pid, arm in self._buckets.get(b_key, {}).items():
                a, b = arm.effective_alpha_beta(
                    current_step=step,
                    discount_gamma=self.discount_gamma,
                    prior_alpha=self.prior_alpha,
                    prior_beta=self.prior_beta,
                )
                arms_out[pid] = {
                    "pulls": arm.pulls,
                    "empirical_mean": round(arm.empirical_mean, 6),
                    "posterior_mean": round(a / (a + b), 6),
                    "effective_alpha": round(a, 6),
                    "effective_beta": round(b, 6),
                }
            return {
                "policy": self.policy,
                "context_bucket": b_key,
                "bucket_step": step,
                "arms": arms_out,
            }

        return {
            "schema": BANDIT_ROUTER_SCHEMA,
            "policy": self.policy,
            "seed": self.seed,
            "ucb_c": self.ucb_c,
            "discount_gamma": self.discount_gamma,
            "total_updates": self._total_updates,
            "buckets": {
                b_key: self.stats(context_bucket=b_key)["arms"]
                for b_key in self._buckets
            },
        }

    def to_dict(self) -> dict[str, Any]:
        rng_ver, rng_internal, rng_gauss = self._rng.getstate()
        return {
            "schema": BANDIT_ROUTER_SCHEMA,
            "policy": self.policy,
            "seed": self.seed,
            "ucb_c": self.ucb_c,
            "discount_gamma": self.discount_gamma,
            "prior_alpha": self.prior_alpha,
            "prior_beta": self.prior_beta,
            "total_updates": self._total_updates,
            "bucket_steps": dict(self._bucket_steps),
            "buckets": {
                b_key: {pid: arm.to_dict() for pid, arm in arms.items()}
                for b_key, arms in self._buckets.items()
            },
            "rng_state": [int(rng_ver), list(rng_internal), rng_gauss],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KVLayerBanditRouter:
        if not isinstance(data, Mapping):
            raise ValueError("Bandit router payload must be a JSON object")
        if "schema" in data and data["schema"] != BANDIT_ROUTER_SCHEMA:
            raise ValueError(
                f"Unsupported bandit router schema {data['schema']!r}; expected {BANDIT_ROUTER_SCHEMA!r}"
            )
        router = cls(
            policy=str(data.get("policy", "discounted_thompson")),
            seed=int(data.get("seed", 0)),
            ucb_c=float(data.get("ucb_c", math.sqrt(2.0))),
            discount_gamma=float(data.get("discount_gamma", 0.95)),
            prior_alpha=float(data.get("prior_alpha", 1.0)),
            prior_beta=float(data.get("prior_beta", 1.0)),
        )
        total_updates = int(data.get("total_updates", 0))
        if total_updates < 0:
            raise ValueError(f"total_updates must be >= 0, got {total_updates}")
        router._total_updates = total_updates

        raw_steps = data.get("bucket_steps") or {}
        if not isinstance(raw_steps, Mapping):
            raise ValueError("bucket_steps must be a mapping")
        router._bucket_steps = {}
        for k, v in raw_steps.items():
            step_val = int(v)
            if step_val < 0:
                raise ValueError(f"bucket_steps[{k!r}] must be >= 0, got {step_val}")
            router._bucket_steps[str(k)] = step_val

        raw_buckets = data.get("buckets") or {}
        if not isinstance(raw_buckets, Mapping):
            raise ValueError("buckets must be a mapping")
        for b_key, arms_map in raw_buckets.items():
            if not isinstance(arms_map, Mapping):
                raise ValueError(f"Bucket {b_key!r} arms must be a mapping")
            b_str = str(b_key)
            router._buckets[b_str] = {}
            router._bucket_steps.setdefault(b_str, 0)
            for pid, arm_dict in arms_map.items():
                arm = BanditArmState.from_dict(arm_dict)
                router._buckets[b_str][str(pid)] = arm
                router._page_to_buckets.setdefault(str(pid), set()).add(b_str)

        rng_state = data.get("rng_state")
        if rng_state is not None:
            if not (isinstance(rng_state, list) and len(rng_state) == 3 and isinstance(rng_state[1], list)):
                raise ValueError("Invalid rng_state format in bandit router payload")
            try:
                router._rng.setstate(
                    (int(rng_state[0]), tuple(int(x) for x in rng_state[1]), rng_state[2])
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Corrupted rng_state in bandit router payload: {exc}") from exc
        return router

    def save(self, path: str | Path) -> dict[str, Any]:
        """Atomically persist bandit router state (including RNG state) to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), sort_keys=True, indent=2), encoding="utf-8")
        safe_replace(tmp, target)
        return {
            "ok": True,
            "path": str(target),
            "policy": self.policy,
            "total_updates": self._total_updates,
            "n_buckets": len(self._buckets),
        }

    @classmethod
    def load(cls, path: str | Path) -> KVLayerBanditRouter:
        """Load bandit router state from JSON."""
        target = Path(path)
        raw = json.loads(target.read_text(encoding="utf-8"))
        return cls.from_dict(raw)


__all__ = [
    "BANDIT_ROUTER_SCHEMA",
    "SUPPORTED_POLICIES",
    "BanditArmState",
    "KVLayerBanditRouter",
    "verifier_reward_from_verdict",
]
