"""Candidate guard checks from the LIVE feedback-loop cycles (live trials 1-2 reviewed 9 Oct 2026).
Window-level, role-independent, use only fields the model sees (from/to/selector/order/gasPrice/status/token_transfers),
like the other guard checks. Return ("pass" | "veto" | "abstain", reason)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import auditor as J

GENERIC = J.GENERIC_SELECTORS | {"0xa22cb465", "0x42842e0e"}       # + setApprovalForAll, safeTransferFrom


def _routers():
    import guard_rules as guard
    return guard.AGGREGATORS_C2


def l0_same_fn_race(w):
    """displacement needs a race for the same action: two different senders call the same (non-router) contract and the
    same (non-generic) function, and the earlier one pays a strictly higher gas price.
    Live review: most L0 alarms were ordinary swaps through public routers or unrelated calls."""
    txs = J._txs(w); R = _routers()
    for i, a in enumerate(txs):
        if J._h(a.get("to")) in R or J._sel(a) in GENERIC:
            continue
        for v in txs[i + 1:]:
            ga, gv = J._gp(a), J._gp(v)
            if (J._h(a.get("from")) != J._h(v.get("from")) and J._h(a.get("to")) == J._h(v.get("to")) and J._sel(a) == J._sel(v)
                    and ga is not None and gv is not None and ga > gv):
                return "pass", "same-function race with a gas premium"
    return "veto", "no two senders racing for the same function on a non-router contract with a gas premium"


def l1_two_legs(w):
    """insertion needs the attacker to trade twice around someone else: one sender (or the same non-router contract)
    has two token-moving transactions in one block with another sender's token-moving transaction between them.
    No gas-price condition (after the Merge sandwiches are ordered by builders, not by gas: 3/32 live sandwiches paid more)."""
    txs = J._txs(w); R = _routers()
    moving = [t for t in txs if J._tokens(t)]
    if not any(t.get("token_transfers") for t in txs):
        return "abstain", "no token transfer data"
    for i, a in enumerate(moving):
        for j in range(i + 1, len(moving)):
            b = moving[j]
            if a.get("blockNumber") != b.get("blockNumber"):
                continue
            same = J._h(a.get("from")) == J._h(b.get("from")) or (J._h(a.get("to")) == J._h(b.get("to")) and J._h(a.get("to")) not in R)
            if not same:
                continue
            if any(J._h(v.get("from")) != J._h(a.get("from")) and v.get("blockNumber") == a.get("blockNumber") for v in moving[i + 1:j]):
                return "pass", "two legs of one actor around another sender's token move"
    return "veto", "no actor with two token-moving legs around another sender in one block"


def l1_not_router_nogas(w):
    """C1-L1 without its gas-price condition (post-Merge sandwiches rarely pay more gas than the victim)."""
    txs = J._txs(w); R = _routers(); unknown = False
    for i, a in enumerate(txs):
        if J._h(a.get("to")) in R:
            continue
        for j in range(i + 1, len(txs)):
            v = txs[j]
            if J._h(a.get("from")) == J._h(v.get("from")) or a.get("blockNumber") != v.get("blockNumber"):
                continue
            for p in txs[j + 1:]:
                if p.get("blockNumber") != v.get("blockNumber"):
                    continue
                ta, tp = J._tokens(a), J._tokens(p)
                if ta is None or tp is None:
                    unknown = True; continue
                if ta & tp:
                    return "pass", "sandwich triple, attacker not a public router"
    return ("abstain", "token data missing") if unknown else ("veto", "no sandwich triple whose attacker leg is a bot contract")


CHECKS = {"l0_same_fn_race": l0_same_fn_race, "l1_two_legs": l1_two_legs, "l1_not_router_nogas": l1_not_router_nogas}


# ---- live feedback loop (loop_live) cycle 1: role checks with the ROLE RESOLVER's named transactions ----
# (the original loop rejected role checks because v23 named the wrong transactions; the resolver names them reliably)
_RR = None


def _resolve(w, lab):
    global _RR
    if _RR is None:
        import sys
        from pathlib import Path
        import paths as _pp
        from role_resolver import RoleResolver
        _RR = RoleResolver.load(_pp.ROLE_RESOLVER_PKL, _pp.ROLE_RESOLVER_PARAMS)
    return _RR.resolve(w, lab)


def _txmap(w):
    return {J._h(t.get("hash")): t for t in w.get("transactions") or []}


def l1_resolver_triple(w):
    """insertion needs a sandwich the resolver can name: front < victim < back in one block, front and back by the same
    sender (or the same non-router contract), victim from another sender."""
    r = _resolve(w, "1"); T = _txmap(w); R = _routers()
    a, v, p = T.get(r.get("attacker_tx")), T.get(r.get("victim_tx")), T.get(r.get("profit_tx"))
    if not (a and v and p):
        return "veto", "no complete front / victim / back triple named"
    if not (J._key(a) < J._key(v) < J._key(p)) or not (a.get("blockNumber") == v.get("blockNumber") == p.get("blockNumber")):
        return "veto", "named legs not in front < victim < back order in one block"
    same = J._h(a.get("from")) == J._h(p.get("from")) or (J._h(a.get("to")) == J._h(p.get("to")) and J._h(a.get("to")) not in R)
    if not same or J._h(v.get("from")) == J._h(a.get("from")):
        return "veto", "front and back are not one actor around another sender"
    return "pass", "named sandwich triple"


def l0_resolver_pair(w):
    """displacement needs a pair the resolver can name: attacker earlier than the victim, different sender, strictly
    higher gas price (100 % of labelled L0)."""
    r = _resolve(w, "0"); T = _txmap(w)
    a, v = T.get(r.get("attacker_tx")), T.get(r.get("victim_tx"))
    if not (a and v):
        return "veto", "no victim named"
    if J._h(a.get("from")) == J._h(v.get("from")) or not (J._key(a) < J._key(v)):
        return "veto", "named attacker is not an earlier, different sender"
    ga, gv = J._gp(a), J._gp(v)
    if ga is None or gv is None or ga <= gv:
        return "veto", "named attacker does not outbid the victim"
    return "pass", "named earlier higher-gas displacement pair"


CHECKS.update({"l1_resolver_triple": l1_resolver_triple, "l0_resolver_pair": l0_resolver_pair})


def _top_attackers(w, lab, k=3):
    _resolve(w, lab)                                   # loads the resolver
    out, sc, p = _RR.resolve(w, lab, return_scores=True)
    return [x for x, _ in sorted(p.items(), key=lambda kv: -kv[1])[:k]]


def l1_resolver_triple_k(w, k=3):
    """like l1_resolver_triple, but anchored on the resolver's top-k attacker candidates: pass if one of them has a back
    leg (same sender / same non-router contract, same block, later) with another sender's token-moving tx in between."""
    T = _txmap(w); R = _routers(); txs = J._txs(w)
    for ah in _top_attackers(w, "1", k):
        a = T.get(ah)
        if not a:
            continue
        for b in txs:
            if b is a or b.get("blockNumber") != a.get("blockNumber") or not (J._key(a) < J._key(b)):
                continue
            same = J._h(a.get("from")) == J._h(b.get("from")) or (J._h(a.get("to")) == J._h(b.get("to")) and J._h(a.get("to")) not in R)
            if not same:
                continue
            if any(J._key(a) < J._key(v) < J._key(b) and J._h(v.get("from")) != J._h(a.get("from")) for v in txs):
                return "pass", "top attacker candidate has a back leg around another sender"
    return "veto", "none of the resolver's top attacker candidates has a back leg around another sender"


def l0_resolver_pair_k(w, k=3):
    """like l0_resolver_pair, anchored on the resolver's top-k attacker candidates: pass if one of them precedes a
    different sender's tx that it outbids on gas price."""
    T = _txmap(w); txs = J._txs(w)
    for ah in _top_attackers(w, "0", k):
        a = T.get(ah)
        if not a:
            continue
        ga = J._gp(a)
        for v in txs:
            gv = J._gp(v)
            if v is a or J._h(v.get("from")) == J._h(a.get("from")) or not (J._key(a) < J._key(v)):
                continue
            if ga is not None and gv is not None and ga > gv:
                return "pass", "top attacker candidate outbids a later sender"
    return "veto", "none of the resolver's top attacker candidates outbids a later, different sender"


CHECKS.update({"l1_resolver_triple_k": l1_resolver_triple_k, "l0_resolver_pair_k": l0_resolver_pair_k})


def l1_resolver_triple_kt(w, k=3):
    """l1_resolver_triple_k, but the back leg may also be a different actor if it trades a token of the front leg
    (4 % of labelled insertions use different senders/contracts for the two legs)."""
    T = _txmap(w); R = _routers(); txs = J._txs(w)
    for ah in _top_attackers(w, "1", k):
        a = T.get(ah)
        if not a:
            continue
        ta = J._tokens(a)
        for b in txs:
            if b is a or b.get("blockNumber") != a.get("blockNumber") or not (J._key(a) < J._key(b)):
                continue
            same = J._h(a.get("from")) == J._h(b.get("from")) or (J._h(a.get("to")) == J._h(b.get("to")) and J._h(a.get("to")) not in R)
            tb = J._tokens(b)
            if not same and not (ta and tb and ta & tb):
                continue
            if any(J._key(a) < J._key(v) < J._key(b) and J._h(v.get("from")) not in (J._h(a.get("from")), J._h(b.get("from"))) for v in txs):
                return "pass", "top attacker candidate has a back leg (same actor or same token) around another sender"
    return "veto", "none of the resolver's top attacker candidates has a back leg around another sender"


CHECKS.update({"l1_resolver_triple_kt": l1_resolver_triple_kt})


def l34_resolver_race_k(w, lab, k=3):
    """mint sniping / NFT buy displacement: one of the resolver's top-k attacker candidates calls the same contract and
    function as a later, different sender and pays at least its gas price."""
    T = _txmap(w); txs = J._txs(w)
    for ah in _top_attackers(w, lab, k):
        a = T.get(ah)
        if not a:
            continue
        for v in txs:
            if v is a or J._h(v.get("from")) == J._h(a.get("from")) or not (J._key(a) < J._key(v)):
                continue
            if J._h(v.get("to")) == J._h(a.get("to")) and J._sel(v) == J._sel(a) and (J._gp(a) or 0) >= (J._gp(v) or 0):
                return "pass", "top attacker candidate wins a same-function race"
    return "veto", "no top attacker candidate wins a same-function race against a later sender"


CHECKS.update({"l1_resolver_triple_kt2": lambda w: l1_resolver_triple_kt(w, 2), "l0_resolver_pair_k2": lambda w: l0_resolver_pair_k(w, 2),
               "l4_resolver_race_k": lambda w: l34_resolver_race_k(w, "4"), "l3_resolver_race_k": lambda w: l34_resolver_race_k(w, "3")})

CHECKS.update({"l1_resolver_triple_kt1": lambda w: l1_resolver_triple_kt(w, 1), "l0_resolver_pair_k1": lambda w: l0_resolver_pair_k(w, 1),
               "l4_resolver_race_k1": lambda w: l34_resolver_race_k(w, "4", 1), "l4_resolver_race_k2": lambda w: l34_resolver_race_k(w, "4", 2)})


def _args(t):
    x = (t.get("input") or "").lower(); x = x[2:] if x.startswith("0x") else x; x = x[8:]
    return {x[i:i + 64] for i in range(0, len(x) - 63, 64)} - {"0" * 64}


def l0_resolver_displace_k1(w):
    """top attacker candidate precedes a different sender that it outbids AND that victim reverted or shares a calldata
    argument / token with it (Torres displacement as labelled: victim reverted in 84 %)."""
    T = _txmap(w); txs = J._txs(w)
    for ah in _top_attackers(w, "0", 1):
        a = T.get(ah)
        if not a:
            continue
        for v in txs:
            if v is a or J._h(v.get("from")) == J._h(a.get("from")) or not (J._key(a) < J._key(v)):
                continue
            if (J._gp(a) or 0) <= (J._gp(v) or 0):
                continue
            ta, tv = J._tokens(a), J._tokens(v)
            if str(v.get("status")) in ("0", "0x0") or (_args(a) & _args(v)) or (ta and tv and ta & tv):
                return "pass", "top candidate displaces a reverted / copied victim"
    return "veto", "top candidate displaces no reverted or copied victim"


def l1_resolver_sandwich_k1(w):
    """top attacker candidate has a back leg by the same actor (sender or non-router contract) in the same block with a
    victim in between that trades a token of the front leg (or token data missing)."""
    T = _txmap(w); R = _routers(); txs = J._txs(w)
    for ah in _top_attackers(w, "1", 1):
        a = T.get(ah)
        if not a:
            continue
        ta = J._tokens(a)
        for b in txs:
            if b is a or b.get("blockNumber") != a.get("blockNumber") or not (J._key(a) < J._key(b)):
                continue
            tb = J._tokens(b)
            same = J._h(a.get("from")) == J._h(b.get("from")) or (J._h(a.get("to")) == J._h(b.get("to")) and J._h(a.get("to")) not in R) \
                or (ta and tb and ta & tb)
            if not same:
                continue
            for v in txs:
                if J._key(a) < J._key(v) < J._key(b) and J._h(v.get("from")) not in (J._h(a.get("from")), J._h(b.get("from"))):
                    tv = J._tokens(v)
                    if ta is None or tv is None or (ta & tv):
                        return "pass", "front / victim / back around a shared token"
    return "veto", "no front / victim / back of one actor around a shared token"


CHECKS.update({"l0_resolver_displace_k1": l0_resolver_displace_k1, "l1_resolver_sandwich_k1": l1_resolver_sandwich_k1})


def _victim_conf(w, lab, role, thr):
    """veto when the resolver's best score for the victim-side role is below thr (the window offers no plausible victim)."""
    _resolve(w, lab)
    out, sc, p = _RR.resolve(w, lab, return_scores=True)
    s = sc.get(role)
    if s is None:
        return "abstain", "no score"
    return ("pass", f"{role} score {s:.3f}") if s >= thr else ("veto", f"best {role} score {s:.3f} < {thr}")


for _lab, _role in (("0", "victim_tx"), ("1", "victim_tx"), ("3", "victim_tx"), ("4", "victim_tx")):
    for _t in (0.005, 0.01, 0.02, 0.05):
        CHECKS[f"vconf_{_lab}_{_t}"] = (lambda w, L=_lab, R=_role, T=_t: _victim_conf(w, L, R, T))
CHECKS["l3_resolver_race_k1"] = lambda w: l34_resolver_race_k(w, "3", 1)
