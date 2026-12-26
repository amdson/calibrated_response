"""Composable multi-pass elicitation: enrichers over a shared state.

One uniform node state — (question, variables, estimates, requests) — and a
library of enricher functions that each map state -> new variables and/or
new estimates and/or new requests. A protocol is an explicit list of enricher
applications; the runner merges each delta back with a simple union. This
makes elicitation approaches mix-and-match: fermi breakdowns, correlate
mining, marginal batteries, target couplings, and re-estimation are all the
same shape.

Union semantics (deliberate):
- Estimates are kept as elicited (dupes appended, no aggregation code), but
  repeats are only meaningful when they are INDEPENDENT draws. A fill pass
  that can see a prior answer to the same quantity just echoes it, and k
  echoed copies act on the solver as one penalty at sd/sqrt(k) — a free
  sqrt(k) sharpening of whatever the LLM already said (the 2026-07-14 pilot
  echo bug). Two rules follow:
  (a) ``propose_requests`` never re-requests a quantity that already has an
      estimate — the echo is removed at the source; and
  (b) genuine repeats come from re-running ``fill_requests`` with
      ``hide_estimates=True``, a fresh context in which prior estimates are
      not shown, so the draw is independent.
  The solver folds whatever repeats remain via ``collapse_repeats`` (on by
  default there): duplicates count once, disagreement widens.
- When estimates are rendered INTO a prompt as data, duplicates collapse to
  one sample per quantity (the first elicited) so the model reads a clean
  belief state.
- Requests are estimates with the value left blank ("P(target = True | x >
  5)"), stored as rendered quantity strings and deduplicated by structural
  key. ``fill_requests`` answers every open request each time it runs.

Every enricher is bounded: one LLM call per application (retries live in the
runner), and ``propose_requests`` is pure code. Worst-case calls per question
is len(llm nodes) * (retries + 1), readable off the protocol before launch.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Optional

from calibrated_response.models.variable import (BinaryVariable,
                                                 ContinuousVariable,
                                                 Variable, VariableList)
from calibrated_response.models.query import (ConditionalProbabilityEstimate,
                                              CorrelationEstimate,
                                              EqualityProposition,
                                              EstimateUnion,
                                              ExpectationEstimate,
                                              InequalityProposition,
                                              OddsRatioEstimate,
                                              ProbabilityEstimate)
from calibrated_response.models.natural_response import (NaturalEstimateList,
                                                         parse_natural_syntax)
from calibrated_response.generation.prompts import format_variables_for_prompt

TARGET_NAME = "target"


# ---------------------------------------------------------------------------
# quantities: the identity of an estimate, independent of its value
# ---------------------------------------------------------------------------

def quantity_str(est: EstimateUnion) -> str:
    """'P(target = True | x > 5.0)' — the estimate minus its value."""
    return est.to_query_estimate().rsplit(" = ", 1)[0]


def quantity_key(est: EstimateUnion) -> tuple:
    """Structural identity: same quantity <=> same key (condition order and
    corr argument order are normalised away). The relation is part of the
    identity — a point belief `P(x > t) = 0.3` and a ceiling `P(x > t) < 0.3`
    are different statements about the same quantity and must never collapse
    or block each other. Every key ends with the relation, so callers that
    care only about the quantity can compare `key[:-1]`."""
    t = est.estimate_type
    rel = getattr(est, "relation", "eq")
    if t == "probability":
        return ("P", est.proposition.to_query_proposition(), rel)
    if t == "conditional_probability":
        return ("P", est.proposition.to_query_proposition(),
                tuple(sorted(c.to_query_proposition() for c in est.conditions)),
                rel)
    if t == "expectation":
        return ("E", est.variable, rel)
    if t == "conditional_expectation":
        return ("E", est.variable,
                tuple(sorted(c.to_query_proposition() for c in est.conditions)),
                rel)
    if t == "correlation":
        return ("Corr", tuple(sorted((est.variable_a, est.variable_b))), rel)
    if t == "odds_ratio":
        return ("OR", tuple(sorted((est.proposition_a.to_query_proposition(),
                                    est.proposition_b.to_query_proposition()))),
                tuple(sorted(c.to_query_proposition() for c in est.conditions)),
                rel)
    if t == "equation":
        return ("EQ", est.lhs, est.rhs, rel)
    raise ValueError(f"unknown estimate type {t!r}")


def key_of_request(expr: str) -> tuple:
    """Key of a rendered quantity string (parse it with a dummy value)."""
    return quantity_key(parse_natural_syntax(f"{expr} = 0.5"))


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def collapse_repeats(estimates, prob_logit_sd: float = 0.3):
    """Fold repeated estimates of one quantity into a single estimate whose
    ``sd`` reflects the spread across the repeats.

    Why this is needed: k plain quadratic penalties on the same quantity sum
    to ONE penalty at their mean with weight k*w — i.e. effective sd/sqrt(k),
    a sqrt(k) sharpening that ignores whether the repeats agree. So naive
    repeats (v1x2's extra fill) always *increase* confidence, even when the
    fills contradict each other. That is anti-calibration.

    Instead, each group of k repeats becomes one estimate at the logit-space
    median with belief width

        sd = max(prob_logit_sd,  std(logit(p_i)))

    Duplicates count once; disagreement widens past a single estimate's
    trust; nothing ever sharpens for free. (An earlier version floored at
    ``prob_logit_sd / sqrt(k)`` — but ``prob_logit_sd`` encodes how much we
    trust this claim about the world, and sampling the LLM more times does
    not make its claim more reliable; for an echoed duplicate it is not even
    sampling. That floor reproduced exactly the sqrt(k) sharpening this
    function exists to prevent.) Requires ``Estimate.sd`` support in the
    solver (``DistributionBuilder`` honours it under the logit penalty).

    Pure, order-preserving (first occurrence wins the slot); singletons pass
    through untouched (``sd`` stays None -> solver global default).
    """
    groups: dict = {}
    order: list = []
    for e in estimates:
        k = quantity_key(e)
        if k not in groups:
            groups[k] = []
            order.append(k)
        groups[k].append(e)

    out = []
    for key in order:
        grp = groups[key]
        if len(grp) == 1:
            out.append(grp[0])
            continue
        rep, t = grp[0], grp[0].estimate_type
        if t in ("probability", "conditional_probability"):
            ls = [_logit(g.probability) for g in grp]
            sd = max(prob_logit_sd, statistics.pstdev(ls))
            center = 1.0 / (1.0 + math.exp(-statistics.median(ls)))
            out.append(rep.model_copy(update={"probability": center, "sd": sd}))
        elif t in ("expectation", "conditional_expectation"):
            vs = [g.expected_value for g in grp]
            spread = statistics.pstdev(vs)
            out.append(rep.model_copy(update={
                "expected_value": statistics.median(vs),
                "sd": spread if spread > 0 else None}))
        elif t == "correlation":
            cs = [g.correlation for g in grp]
            out.append(rep.model_copy(update={
                "correlation": statistics.median(cs)}))
        elif t == "odds_ratio":
            ls = [math.log(g.odds_ratio) for g in grp]
            out.append(rep.model_copy(update={
                "odds_ratio": math.exp(statistics.median(ls)),
                "sd": max(prob_logit_sd, statistics.pstdev(ls))}))
        else:
            out.append(rep)
    return out


def negate(prop):
    """The complement event, when it is expressible in the grammar."""
    if isinstance(prop, EqualityProposition) and isinstance(prop.value, bool):
        return EqualityProposition(variable=prop.variable, value=not prop.value)
    if isinstance(prop, InequalityProposition):
        return InequalityProposition(variable=prop.variable,
                                     threshold=prop.threshold,
                                     is_lower_bound=not prop.is_lower_bound)
    return None


def _is_canonical_positive(prop) -> bool:
    """Deterministic polarity choice when pairing ``(b, not b)`` into ``OR``."""
    if isinstance(prop, EqualityProposition) and isinstance(prop.value, bool):
        return bool(prop.value)
    if isinstance(prop, InequalityProposition):
        return bool(prop.is_lower_bound)
    return True


def complements_to_odds_ratios(
    estimates,
    *,
    default_sd: float = 0.4,
    keep_unpaired: bool = True,
    max_abs_log_or: float = 5.0,
) -> list:
    """Convert matched complementary conditional arms into symmetric ``OR``s.

    Given ``P(A | B, C) = p1`` and ``P(A | not B, C) = p0`` (point beliefs
    ``relation == "eq"``), the base-rate error in ``A`` cancels in the log
    odds ratio ``log OR(A, B | C) = logit(p1) - logit(p0)``, making the link
    symmetric and decoupling it from base rates.  Benchmarks on both
    probabilistic circuits and real LLM elicitations (NHANES/GSS/trading days)
    show ``OR(A, B)`` carries the highest information per link and eliminates
    base-rate drift and conditioning-direction swaps.

    Unpaired estimates pass through untouched when ``keep_unpaired=True``.
    """
    # Map (prop_a_key, context_key, cond_var_key) -> {polarity_bool: (idx, est, prop_b)}
    arm_buckets: dict = {}
    for idx, e in enumerate(estimates):
        if (
            e.estimate_type != "conditional_probability"
            or getattr(e, "relation", "eq") != "eq"
            or not e.conditions
        ):
            continue
        # Try matching any single condition whose complement exists
        a_key = e.proposition.to_query_proposition()
        for ci, c_prop in enumerate(e.conditions):
            neg = negate(c_prop)
            if neg is None:
                continue
            pos_prop = c_prop if _is_canonical_positive(c_prop) else neg
            pol = _is_canonical_positive(c_prop)
            ctx = tuple(
                sorted(
                    p.to_query_proposition()
                    for j, p in enumerate(e.conditions)
                    if j != ci
                )
            )
            bkey = (a_key, ctx, pos_prop.to_query_proposition())
            slot = arm_buckets.setdefault(bkey, {})
            if pol not in slot:
                slot[pol] = (idx, e, pos_prop, [p for j, p in enumerate(e.conditions) if j != ci])

    consumed: set[int] = set()
    emitted_at: dict[int, OddsRatioEstimate] = {}
    for bkey, slot in arm_buckets.items():
        if True not in slot or False not in slot:
            continue
        i_pos, e_pos, pos_prop, ctx_props = slot[True]
        i_neg, e_neg, _, _ = slot[False]
        if i_pos in consumed or i_neg in consumed:
            continue
        consumed.add(i_pos)
        consumed.add(i_neg)
        lor = _logit(e_pos.probability) - _logit(e_neg.probability)
        lor = max(-max_abs_log_or, min(max_abs_log_or, lor))
        sd = max(
            e_pos.sd if e_pos.sd is not None else default_sd,
            e_neg.sd if e_neg.sd is not None else default_sd,
        )
        emitted_at[min(i_pos, i_neg)] = OddsRatioEstimate(
            id=f"OR_{e_pos.id}",
            proposition_a=e_pos.proposition,
            proposition_b=pos_prop,
            conditions=ctx_props,
            odds_ratio=math.exp(lor),
            relation="eq",
            sd=sd,
        )

    out = []
    for idx, e in enumerate(estimates):
        if idx in emitted_at:
            out.append(emitted_at[idx])
        elif idx in consumed:
            continue
        elif keep_unpaired:
            out.append(e)
    return out


def combine_estimates(
    sources,
    *,
    default_prob_sd: float = 0.3,
    default_link_sd: float = 0.4,
    convert_complements: bool = True,
) -> list:
    """Reliability-weighted combination of estimates from multiple LLMs / passes.

    ``sources`` is a sequence of ``(estimates, spec)`` where ``spec`` is an
    optional dict with per-source calibrated noise widths:
      * ``prob_sd``: log-odds sd for unconditional base-rate ``P(a)``
      * ``link_sd``: log-odds sd for links (``OR``, ``P(a | b)``)
      * ``exp_sd``:  optional value-unit sd for expectations
      * ``corr_sd``: optional sd for correlations

    Within each source, matched complementary arms ``(P(a|b), P(a|not b))`` are
    first converted to symmetric ``OR(a, b)`` (when ``convert_complements=True``)
    so base-rate calibration errors in a weaker model never corrupt link pools.
    Identical quantities across sources (including unordered ``OR(a, b)``) are
    pooled by inverse-variance weighting in log-odds / log-OR space with
    disagreement-widened ``sd`` (base-rate precision is floored at the best
    single source so correlated training priors do not over-sharpen marginals).
    """
    groups: dict = {}
    order: list = []

    def _eff_sd(est, spec):
        t = est.estimate_type
        if t == "probability":
            base = float(spec.get("prob_sd", default_prob_sd))
        elif t in ("conditional_probability", "odds_ratio"):
            base = float(spec.get("link_sd", default_link_sd))
        elif t in ("expectation", "conditional_expectation"):
            base = spec.get("exp_sd")
        elif t == "correlation":
            base = spec.get("corr_sd")
        else:
            base = None
        if est.sd is not None and base is not None:
            return max(float(est.sd), float(base))
        return float(est.sd) if est.sd is not None else (float(base) if base is not None else None)

    for src in sources:
        ests, spec = (src[0], src[1] or {}) if isinstance(src, tuple) else (src, {})
        link_sd = float(spec.get("link_sd", default_link_sd))
        if convert_complements:
            ests = complements_to_odds_ratios(ests, default_sd=link_sd)
        for e in ests:
            k = quantity_key(e)
            if k not in groups:
                groups[k] = []
                order.append(k)
            groups[k].append((e, _eff_sd(e, spec)))

    out = []
    for key in order:
        grp = groups[key]
        rep, sd0 = grp[0]
        t = rep.estimate_type
        if len(grp) == 1:
            out.append(rep.model_copy(update={"sd": sd0}) if sd0 is not None else rep)
            continue

        if t in ("probability", "conditional_probability"):
            vals = [_logit(e.probability) for e, _ in grp]
            sds = [s if (s is not None and s > 0) else default_prob_sd for _, s in grp]
            ws = [1.0 / (s * s) for s in sds]
            wsum = sum(ws)
            mu = sum(w * v for w, v in zip(ws, vals)) / wsum
            dis = sum(w * (v - mu) ** 2 for w, v in zip(ws, vals)) / wsum
            floor_var = (min(sds) ** 2) if t == "probability" else 0.0
            sd_c = math.sqrt(max(1.0 / wsum, floor_var) + dis)
            center = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, mu))))
            out.append(rep.model_copy(update={"probability": center, "sd": sd_c}))
        elif t == "odds_ratio":
            vals = [math.log(max(e.odds_ratio, 1e-6)) for e, _ in grp]
            sds = [s if (s is not None and s > 0) else default_link_sd for _, s in grp]
            ws = [1.0 / (s * s) for s in sds]
            wsum = sum(ws)
            mu = sum(w * v for w, v in zip(ws, vals)) / wsum
            dis = sum(w * (v - mu) ** 2 for w, v in zip(ws, vals)) / wsum
            sd_c = math.sqrt((1.0 / wsum) + dis)
            out.append(rep.model_copy(update={
                "odds_ratio": math.exp(max(-5.0, min(5.0, mu))),
                "sd": sd_c,
            }))
        elif t in ("expectation", "conditional_expectation"):
            vals = [e.expected_value for e, _ in grp]
            sds = [s for _, s in grp if s is not None and s > 0]
            if len(sds) == len(grp):
                ws = [1.0 / (s * s) for s in sds]
                wsum = sum(ws)
                mu = sum(w * v for w, v in zip(ws, vals)) / wsum
                dis = sum(w * (v - mu) ** 2 for w, v in zip(ws, vals)) / wsum
                sd_c = math.sqrt((1.0 / wsum) + dis)
            else:
                mu = statistics.median(vals)
                sd_c = statistics.pstdev(vals) or None
            out.append(rep.model_copy(update={"expected_value": mu, "sd": sd_c}))
        elif t == "correlation":
            vals = [e.correlation for e, _ in grp]
            out.append(rep.model_copy(update={"correlation": statistics.median(vals)}))
        else:
            out.append(rep)
    return out


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------

@dataclass
class State:
    """The one node state every enricher reads and extends."""
    question: str                       # full prompt context for the entry
    variables: list                     # variables[0] is the injected target
    estimates: list = field(default_factory=list)        # EstimateUnion, dupes kept
    provenance: list = field(default_factory=list)       # str per estimate
    requests: list = field(default_factory=list)         # quantity strings
    node_log: list = field(default_factory=list)

    # -- rendering (estimates fed to the model as data are deduped) ---------

    def render_variables(self) -> str:
        info = []
        for v in self.variables:
            d = {"name": v.name, "description": v.description,
                 "type": v.type.value}
            for a in ("lower_bound", "upper_bound", "unit"):
                if hasattr(v, a):
                    d[a] = getattr(v, a)
            info.append(d)
        return format_variables_for_prompt(info)

    def dedup_estimates(self) -> list:
        seen, out = set(), []
        for est in self.estimates:
            k = quantity_key(est)
            if k not in seen:
                seen.add(k)
                out.append(est)
        return out

    def render_estimates(self) -> str:
        ests = self.dedup_estimates()
        if not ests:
            return "(none yet)"
        return "\n".join(f"- {e.to_query_estimate()}" for e in ests)

    # -- membership helpers --------------------------------------------------

    def estimate_keys(self) -> set:
        return {quantity_key(e) for e in self.estimates}

    def has_unconditional(self, var_name: str) -> bool:
        for e in self.estimates:
            if e.estimate_type == "probability" and \
                    e.proposition.variable == var_name:
                return True
            if e.estimate_type == "expectation" and e.variable == var_name:
                return True
        return False

    def binaries(self) -> set:
        return {v.name for v in self.variables
                if isinstance(v, BinaryVariable)}


def merge(state: State, node_tag: str, new_vars, new_ests, new_reqs) -> dict:
    """Union a node's delta into the state. Variables dedupe by name,
    requests by structural key; estimates are appended unconditionally
    (except ill-posed binary-binary correlations, which are dropped)."""
    have = {v.name for v in state.variables}
    n_v = 0
    for v in new_vars or ():
        if v.name not in have:
            state.variables.append(v)
            have.add(v.name)
            n_v += 1
    binaries = state.binaries()
    n_e = 0
    for e in new_ests or ():
        if e.estimate_type == "correlation" and \
                e.variable_a in binaries and e.variable_b in binaries:
            continue
        state.estimates.append(e)
        state.provenance.append(node_tag)
        n_e += 1
    have_req = {key_of_request(r) for r in state.requests}
    n_r = 0
    for r in new_reqs or ():
        k = key_of_request(r)
        if k not in have_req:
            state.requests.append(r)
            have_req.add(k)
            n_r += 1
    return {"vars": n_v, "estimates": n_e, "requests": n_r}


# ---------------------------------------------------------------------------
# enrichers: state -> (new_vars, new_ests, new_reqs)
# ---------------------------------------------------------------------------

_GRAMMAR_SYSTEM = """You are an expert forecaster providing calibrated probability and expectation estimates.
Output estimates using concise mathematical notation with brief reasoning.

ESTIMATE FORMATS:
- Probability: P(variable > threshold) = value  or  P(variable = True) = value
- Expectation: E[variable] = value
- Odds Ratio (PREFERRED for event links): OR(event_1, event_2) = value [~ sd]
  (or conditional OR(event_1, event_2 | cond) = value; 1 = unrelated, >1 positive,
  <1 negative such as 1/4; symmetric in event_1 and event_2; leaves base rates untouched)
- Conditional Probability: P(variable > threshold | condition) = value
- Conditional Expectation: E[variable | condition] = value
- Correlation: Corr(variable_1, variable_2) = value between -1 and 1
- One-sided directional bounds (when only a floor or ceiling is clear):
  P(x > t) < 0.2,  P(a = True | b = True) > 0.6,  OR(a, b) > 2.0

RULES:
- Use P(...) for probabilities, OR(...) for odds ratios, E[...] for expectations, Corr(...) for correlations
- Conditions come after | (pipe symbol); multiple conditions separated by commas
- Probabilities must be between 0 and 1; odds ratios must be strictly positive
- For binary variables use = True or = False; for continuous use > or < with thresholds
- Prefer OR(a, b) or BOTH complementary conditional arms P(a | b) and P(a | not b)
  over isolated one-sided conditionals, so links cannot distort base rates
- Corr(...) is ONLY allowed when at least one variable is continuous; relate two
  binary variables with OR(a, b) or complementary conditionals instead
- Optional '~ w' suffix gives uncertainty in log-odds (e.g. ~ 0.4 confident, ~ 1.0 rough)
- Variable names must exactly match those provided
- Include a brief "logic" explanation for each estimate"""

_VAR_MODES = {
    "drivers": (
        "Identify {n} variables that could help predict the answer — "
        "measurable or estimable, potentially influential, not perfectly "
        "correlated with each other. Emphasise variables that are necessary "
        "preconditions for the outcome."),
    "fermi": (
        "Break the outcome down like a Fermi estimate: identify {n} variables "
        "that are PREREQUISITES of the outcome (and prerequisites of those "
        "prerequisites) — events or quantities such that the outcome is very "
        "unlikely unless they occur or reach a level. Prefer a chain/tree of "
        "necessary conditions over loosely related context."),
    "correlates": (
        "Identify {n} OBSERVABLE quantities likely to be strongly correlated "
        "with the outcome — indices, counts, prices, event-happened-by-date "
        "facts with checkable historical base rates. Avoid latent abstractions "
        "(momentum, sentiment) that cannot be looked up or estimated directly."),
}

_VAR_RULES = """
For each variable provide: a short name (2-4 words, underscores, no spaces),
a concise description, whether it is binary or continuous, an importance in
[0, 1], and for CONTINUOUS variables a lower_bound/upper_bound plus a unit.
Bounds must be EXTREMELY conservative: choose them so wide that the true
value is almost guaranteed to fall in the middle portion of the range, with
genuine probability mass on BOTH sides of your central estimate. A range
whose most likely value sits at or near a bound (e.g. X in [0, 1] when you
expect X near 0) is degenerate and unusable — widen that side well past the
plausible extreme, and if the quantity is pinned at a physical limit (a
count you expect to be zero), reformulate it (log-scale it, broaden its
scope, or make it binary) so the expected value is interior. Scale
continuous variables into roughly the 0.1-10 range when a natural unit
allows it.
Do NOT duplicate or restate any existing variable listed above (including
'target', which is the question outcome itself)."""

_EST_SCOPES = {
    "free": (
        "Generate {n} estimates capturing the joint distribution over these "
        "variables: a mix of unconditional and conditional probabilities and "
        "expectations, plus correlations where one variable is continuous. "
        "REQUIRED: include the direct unconditional estimate "
        "P(target = True) = value. REQUIRED: at least 3 estimates must LINK "
        "'target' to other variables."),
    "marginals": (
        "Give exactly ONE unconditional estimate for EACH variable listed "
        "above: P(name = True) = value for binary variables, E[name] = value "
        "for continuous variables. No conditionals, no correlations."),
    "target_connections": (
        "Generate only PAIRWISE estimates linking 'target' to each other "
        "variable. Prefer symmetric odds ratios OR(target = True, event) = r ~ w "
        "(or BOTH complementary conditional arms P(target = True | c) and "
        "P(target = True | not-c) so base-rate errors cancel), or Corr(target, x) "
        "for continuous x. Cover every variable at least once without repeating "
        "the same link as both OR and conditionals."),
    "odds_ratios": (
        "Generate {n} high-signal symmetric odds ratios OR(event_1, event_2) = r ~ w "
        "covering every variable (target ~2-4 links per variable; skip weak or "
        "near-independent pairs). Remember: 1 = unrelated, >1 go together, <1 go "
        "against each other (fractions like 1/3 allowed), and OR(a, b) = OR(b, a). "
        "Do NOT repeat a pair in reverse order, and append '~ w' in log-odds "
        "reflecting genuine uncertainty (~0.4 confident, ~0.8 moderate, ~1.2 rough)."),
    "both_arms": (
        "Generate complementary conditional pairs covering the strongest links "
        "(target ~2-3 pairs per variable, {n} estimates total): for each linked "
        "pair (a, b), emit BOTH P(a | b) = p1 and P(a | not b) = p0 (flipping "
        "True/False for binary b or >/< for threshold b), so the link's log odds "
        "ratio can be read cleanly without base-rate drift. Do not repeat a pair "
        "in the reverse direction."),
    "pairwise": (
        "Generate estimates linking pairs of NON-target variables to each "
        "other — prefer symmetric OR(a, b) = r ~ w for binary/threshold pairs, "
        "or conditional expectations / correlations when a variable is continuous. "
        "Only include strong, genuine dependencies (~2-3 links per variable); "
        "independent pairs need no estimate."),
    # Spreads, not point expectations: E[x] = 48 tells the solver nothing
    # about whether x clears 50 — without a spread that is decided entirely
    # by the maxent default width. For threshold questions the spread IS the
    # answer, so ask for the p10/p50/p90 of every continuous leaf variable.
    "spreads": (
        "For EACH continuous variable above, state your 10th, 50th and 90th "
        "percentiles for its value, as exactly three estimates per variable:\n"
        "  P(name < q10) = 0.1\n"
        "  P(name < q50) = 0.5\n"
        "  P(name < q90) = 0.9\n"
        "where q10 < q50 < q90 are YOUR quantile values (numbers within the "
        "variable's bounds), reflecting genuine uncertainty — do not make "
        "the interval artificially tight or centre it on a round number. "
        "Binary variables need no estimate. No conditionals, no "
        "correlations."),
}


async def gen_variables(state: State, client, mode: str = "drivers",
                        n: int = 4):
    prompt = (
        f"Question to forecast: {state.question}\n\n"
        f"EXISTING VARIABLES:\n{state.render_variables()}\n\n"
        f"{_VAR_MODES[mode].format(n=n)}\n{_VAR_RULES}\n\n"
        f"Respond in JSON with a 'variables' list."
    )
    result = await client.aquery_structured(
        prompt=prompt, response_model=VariableList,
        system_prompt="You are an expert forecaster decomposing a prediction "
                      "question into measurable variables.",
        temperature=0.7, max_tokens=2000 * n + 8000)
    new = [v for v in result.variables if v.name != TARGET_NAME]
    if not new:
        raise ValueError("no variables survived validation")
    return new, [], []


async def gen_estimates(state: State, client, scope: str = "free",
                        n: Optional[int] = None):
    if scope == "spreads":
        n_cont = sum(isinstance(v, ContinuousVariable)
                     for v in state.variables)
        if n_cont == 0:
            return [], [], []  # all variables binary — nothing to spread
        n = 3 * n_cont
    n = n if n is not None else max(6, 2 * (len(state.variables) - 1))
    prompt = (
        f"Question to forecast: {state.question}\n\n"
        f"AVAILABLE VARIABLES:\n{state.render_variables()}\n\n"
        f"EXISTING ESTIMATES (do not merely restate these):\n"
        f"{state.render_estimates()}\n\n"
        f"{_EST_SCOPES[scope].format(n=n)}\n\n"
        'Respond with JSON: {"estimates": [{"logic": "...", '
        '"expression": "P(x > 5.0) = 0.3"}, ...]}'
    )
    result = await client.aquery_structured(
        prompt=prompt, response_model=NaturalEstimateList,
        system_prompt=_GRAMMAR_SYSTEM,
        temperature=0.7, max_tokens=500 * n + 6000)
    ests = result.convert_all()
    if not ests:
        raise ValueError("no estimates survived parsing")
    return [], ests, []


def propose_requests(state: State, rules=("direct", "marginals",
                                          "complements")):
    """Pure code, no LLM: derive OPEN quantities from the current state.

    Output is filtered against ``state.estimate_keys()``: a quantity that
    already has an estimate is never re-requested. Re-requesting a known
    quantity puts its prior answer in the fill prompt's context, and the
    fill pass echoes it — an identical copy that the solver reads as
    confirmation (the echo bug). Repeats, if wanted, come from re-running
    ``fill_requests(hide_estimates=True)``, not from re-requesting here
    (the old ``repeat_target`` rule did exactly that and is gone).
    """
    reqs: list[str] = []
    if "direct" in rules:
        reqs.append(f"P({TARGET_NAME} = True)")
    if "marginals" in rules:
        for v in state.variables:
            if not state.has_unconditional(v.name):
                reqs.append(f"P({v.name} = True)"
                            if isinstance(v, BinaryVariable) else
                            f"E[{v.name}]")
    if "complements" in rules:
        bounds = {v.name: (v.lower_bound, v.upper_bound)
                  for v in state.variables
                  if isinstance(v, ContinuousVariable)}
        for e in state.estimates:
            if e.estimate_type == "conditional_probability" and \
                    e.proposition.variable == TARGET_NAME and \
                    len(e.conditions) == 1:
                neg = negate(e.conditions[0])
                if neg is None:
                    continue
                if isinstance(neg, InequalityProposition) and \
                        neg.variable in bounds:
                    lo, hi = bounds[neg.variable]
                    # the negated event must have probability mass: skip
                    # complements that fall at/outside the variable's domain
                    # (e.g. negating 'x > 0.0' on a [0, 4] variable)
                    if (neg.is_lower_bound and neg.threshold >= hi) or \
                            (not neg.is_lower_bound and neg.threshold <= lo):
                        continue
                reqs.append(f"P({e.proposition.to_query_proposition()}"
                            f" | {neg.to_query_proposition()})")
    known = state.estimate_keys()
    seen: set = set()
    open_reqs: list[str] = []
    for r in reqs:
        k = key_of_request(r)
        if k in known or k in seen:
            continue
        seen.add(k)
        open_reqs.append(r)
    return [], [], open_reqs


async def fill_requests(state: State, client, hide_estimates: bool = False):
    """Answer every open request.

    ``hide_estimates=True`` withholds the state's existing estimates from
    the prompt, so the answers are independent draws in a fresh context. A
    repeat only carries information when drawn this way: a fill pass that
    can see the prior answer to a quantity echoes it verbatim rather than
    re-sampling. Use it for any fill pass after the first (whose requests
    the first pass already answered)."""
    if not state.requests:
        return [], [], []
    numbered = "\n".join(f"{i + 1}. {r} = ?"
                         for i, r in enumerate(state.requests))
    estimates_block = "" if hide_estimates else (
        f"EXISTING ESTIMATES (context; you may revise your view):\n"
        f"{state.render_estimates()}\n\n")
    prompt = (
        f"Question to forecast: {state.question}\n\n"
        f"AVAILABLE VARIABLES:\n{state.render_variables()}\n\n"
        f"{estimates_block}"
        f"Provide your best estimate for EACH of the following quantities, "
        f"copying the quantity exactly and replacing '?' with your value:\n"
        f"{numbered}\n\n"
        'Respond with JSON: {"estimates": [{"logic": "...", '
        '"expression": "<quantity> = <value>"}, ...]} — one entry per '
        "quantity, in order."
    )
    result = await client.aquery_structured(
        prompt=prompt, response_model=NaturalEstimateList,
        system_prompt=_GRAMMAR_SYSTEM,
        temperature=0.7, max_tokens=400 * len(state.requests) + 6000)
    ests = result.convert_all()
    if not ests:
        raise ValueError("no fills survived parsing")
    return [], ests, []


# name -> (fn, needs_llm). propose_requests is free — it never counts
# against the call budget.
ENRICHERS = {
    "gen_variables": (gen_variables, True),
    "gen_estimates": (gen_estimates, True),
    "propose_requests": (propose_requests, False),
    "fill_requests": (fill_requests, True),
}


def n_llm_calls(protocol: list) -> int:
    """Static worst-case LLM calls per question for one pass (x retries+1)."""
    return sum(1 for name, _ in protocol if ENRICHERS[name][1])
