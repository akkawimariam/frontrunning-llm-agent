"""
Unified Heuristic Checker — All 8 Attack Labels
=================================================
Consolidates heuristic evaluation for the full frontrunning taxonomy:

  Label 0 — Displacement            (Family A, baseline)
  Label 1 — Insertion               (Family B, standalone)
  Label 2 — Suppression             (Family C, standalone)
  Label 3 — NFT Mint Sniping        (Family A)
  Label 4 — NFT Buy Displacement    (Family A)
  Label 5 — NFT Auction Reactive Overbid (Family D, standalone, inverted ordering)
  Label 6 — Liquidation Oracle Displacement (standalone, no victim tx)
  Label 7 — Liquidation Atomic Sandwich     (Family E, standalone, single-tx)

DESIGN CONVENTIONS:

1. TRI-STATE RETURN: every heuristic function returns True, False, or None.
   None means "structurally inapplicable to this label / this entry" —
   NOT the same as False. Downstream (Phase 1 frequency, Phase 2 MC scoring,
   Phase 3 MI) must treat None as excluded-and-renormalized, never as 0.

2. SINGLE SCORED HEURISTIC SET:
   Every label's real, source-verified detection heuristics are returned in
   "overlay_heuristics" and are eligible for Phase 1 frequency analysis,
   Phase 2 weight search/scoring, and Phase 3 MI analysis. The former
   audit-only native-gate distinction was overturned by explicit research
   decision so the validated optimality claim applies uniformly to all
   eight labels. "native_gates" remains in every return value only as an
   always-empty backward-compatibility key.

3. SUPPORTING/INFORMATIONAL SIGNALS are read from `extra` for reference only
   and are NEVER included in the scored output dict. They are debugging/forensic
   metadata, per explicit instruction, and must never reach Phase 1/2/3.
   Examples: baseline RS1-RS5 / wash-trade flags; label-6 H6 bonus deviation
   and H7 competing-liquidator presence; label-7 H5 round-trip buyback and
   H6 repayment-route signal (tiering only), label-6 H2 classification/subtype,
   and label-7 health-factor classification.

4. Field access is defensive throughout (entries may have partial/missing
   data) — mirrors the existing checker's dict-normalization style.
"""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from collections import Counter


class UnifiedHeuristicChecker:

    # ========================================================================
    # DOMAIN GATES — pre-heuristic contract/protocol membership checks
    # ========================================================================
    # Added per explicit design decision (Phase 4 diagnostic finding): several
    # per-label heuristics (both_target_nft_contract, H1_successful_liquidation,
    # H2_position_liquidatable_prior when extra fields are absent) can return
    # a real True/False answer on entries that have nothing to do with that
    # label's actual domain at all -- e.g. two DEX-router-targeting entries
    # satisfying "attacker.to == victim.to" without either transaction being
    # NFT-related, or a generic successful transaction satisfying "attacker
    # tx status == 1" without being a liquidation call at all. On the
    # ORIGINAL, pre-filtered per-label detector outputs this was never a
    # problem (every entry reaching the checker under a given label was
    # already confirmed in-domain by that label's own detector). It only
    # surfaced once Phase 4 began scoring EVERY unlabeled entry against
    # EVERY label jointly, exposing heuristics that assumed domain
    # membership rather than verifying it.
    #
    # FIX: one explicit domain-membership gate per label, checked BEFORE any
    # of that label's real heuristics are computed. If an entry fails its
    # label's domain gate, ALL of that label's heuristics return None
    # (structurally not applicable -- this entry isn't even a candidate for
    # this label), never False. This keeps the fix in exactly one place per
    # label rather than requiring every individual heuristic to separately
    # re-derive domain relevance.
    #
    # Addresses below are copied verbatim from the ORIGINAL Phase 3 mining
    # detectors (phase9_only_mint_detector.py, phase9_only_displacement_
    # detector.py, phase9_only_auction_detector.py, phase10_oracle_detector.py,
    # phase10_atomic_sandwich_detector.py) -- not re-derived or guessed. Each
    # label's set matches exactly the domain scope that label's own original
    # detector used to find its candidates in the first place.

    # Label 3 (Mint Sniping) — direct NFT collection/minter contracts only.
    # Real mint-sniping never routes through a marketplace; per
    # phase9_only_mint_detector.py's NFT_COLLECTIONS + ArtBlocks minter set.
    NFT_MINT_CONTRACTS = {
        "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d",  # BAYC
        "0x60e4d786628fea6478f785a6d7e704777c86a7c6",  # MAYC
        "0xed5af388653567af2f388e6224dc7c4b3241c544",  # Azuki
        "0xb7f7f6c52f2e2fdb1963eab30438024864c313f6",  # Wrapped CryptoPunks
        "0xa7d8d9ef8d8ce8992df33d8b8cf4aebabd5bd270",  # ArtBlocks (platform)
        "0x47e312d99c09ce61a866c83cbbbbed5a4b9d33e7",  # ArtBlocks Legacy V0 minter
        "0x1dec9e52f1320f7deb29cbcd7b7d67f3df785142",  # ArtBlocks MinterSetPrice V0
        "0x934cdc04c434b8dbf3e1265f4f198d70566f7355",  # ArtBlocks MinterSetPrice V1
        "0xfc74fd0f2c7ead04f1e5e9fd82aef55620710d7c",  # ArtBlocks MinterDAExp V0
        "0xd94c7060808f3c876824e57e685702f3834d2e13",  # ArtBlocks MinterDAExp V1
        # Legacy ArtBlocks minters used as live tx.to by phase9_only_mint_detector
        # (confirmed against the labeled Label-3 set — without these, 510/1515
        # mint entries were wrongly domain-gated to all-None).
        "0x0e8bd86663e3c2418900178e96e14c51b2859957",  # ArtBlocks legacy minter (purchase)
        "0xaa6ebab3bf3ce561305bd53e4bd3b3945920b176",  # ArtBlocks legacy minter (purchase)
        "0x32710950b014c2d29ea24f480dd02c7e4610663b",  # ArtBlocks-path minter in labeled set
        "0xd219f61bb5a3ffdecb4362610977f1dab3930ee2",  # ArtBlocks-path minter in labeled set
    }

    # Label 4 (Buy Displacement) — NFT_MARKETPLACES only (victim must route
    # through a marketplace per phase9_only_displacement_detector.py's own
    # marketplace gate; this checker's existing NFT_MARKETPLACES constant,
    # defined further below, is reused rather than duplicated).

    # Label 5 (Auction Reactive Overbid) — Nouns / Lil Nouns auction proxies
    # only, per phase9_only_auction_detector.py.
    AUCTION_PROXIES = {
        "0x830bd73e4184cef73443c15111a1df14e495c706",  # Nouns Auction House proxy
        "0x55e0f7a3bb39a28bd7bcc458e04b3cf00ad3219e",  # Lil Nouns Auction proxy
    }

    # Labels 6/7 (Liquidation Oracle Displacement, Atomic Sandwich) — real
    # lending-protocol contracts only, per phase10_oracle_detector.py /
    # phase10_atomic_sandwich_detector.py. Neither label has a structurally
    # independent victim transaction (label 6 compares attacker vs. oracle;
    # label 7 is a single atomic tx where attacker==victim==profit), so the
    # gate checks the ATTACKER's tx target only -- there is no separate
    # victim-side address to check for either label.
    AAVE_V1_ADDRESS = "0x398ec7346dcd622edc5ae82352f02be94c62d119"
    AAVE_V2_ADDRESS = "0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9"
    COMPOUND_CTOKENS = {
        "0x4ddc2d193948926d02f9b1fe9e1daa0718270ed5",  # cETH
        "0x5d3a536e4d6dbd6114cc1ead35777bab948e3643",  # cDAI
        "0x39aa39c021dfbae8fac545936693ac917d5e7563",  # cUSDC
        "0xf650c3d88d12db855b8bf7d11be6c55a4e07dcc9",  # cUSDT
        "0xc11b1268c1a384e55c48c2391d8d480264a3a7f4",  # cWBTC v1
        "0xccf4429db6322d5c611ee964527d42e5d685dd6a",  # cWBTC v2
        "0x70e36f6bf80a52b3b46b3af8e106cc0ed743e8e4",  # cCOMP
        "0x35a18000230da775cac24873d00ff85bccded550",  # cUNI
        "0x6c8c6b02e7b2be14d4fa6022dfd6d75921d90e4e",  # cBAT
        "0xb3319f5d18bc0d84dd1b4825dcde5d5f7266d407",  # cZRX
        "0x158079ee67fce2f58472a96584a73c7ab9ac95c1",  # cREP
        "0x12392f67bdf24fae0af363c24ac620a2f67dad86",  # cTUSD
        "0xf5dce57282a584d2746faf1593d3121fcac444dc",  # cDAI/cSAI
        "0x041171993284df560249b57358f931d9eb7b925d",  # cUSDP
        "0x7713dd9ca933848f6819f38b8352d9a15ea73f67",  # cFEI
        "0xface851a4921ce59e912d19329929ce6da6eb0c7",  # cLINK
        "0xe65cdb6479bac1e22340e4e755fae7e509ecd06c",  # cAAVE
        "0x95b4ef2869ebd94beb4eee400a99824bf5dc325b",  # cMKR
        "0x4b0181102a0112a2ef11abee5563bb4a3176c9d7",  # cSUSHI
        "0x80a2ae356fc9ef4305676f7a3e2ed04e12c33946",  # cYFI
    }
    LIQUIDATION_CONTRACTS = {AAVE_V1_ADDRESS, AAVE_V2_ADDRESS} | COMPOUND_CTOKENS

    def _domain_gate_passed(self, entry, label):
        """
        Returns True if this entry is structurally in-domain for `label`,
        False otherwise. Callers must map a False result to None for EVERY
        heuristic under that label (never False) -- domain mismatch means
        "not applicable", not "checked and failed".

        CORRECTED (previous version incorrectly gated labels 6/7 on
        attacker.to in LIQUIDATION_CONTRACTS -- confirmed WRONG against
        source: neither _native_gates_label_6 nor _native_gates_label_7
        ever reads attacker_details['to'] at all. Label 6 reads
        attacker_details['extra'] (h2/h3/h4 fields) AND oracle_details
        (a genuinely separate top-level entry field, absent for label 7).
        Label 7 reads ONLY attacker_details['extra']['heuristics'] -- no
        oracle_details, no victim_details. These are two structurally
        DIFFERENT shapes, not one shared liquidation shape; the previous
        `if label in (6, 7): ... a_to in LIQUIDATION_CONTRACTS` merged them
        into one incorrect rule that checked a field neither real detector
        uses. Confirmed via real Phase 1 run: label 6 dropped from 5,982 to
        21 applicable entries (99.65% wrongly gated out), label 7 dropped
        to ZERO applicable entries (100% wrongly gated out) -- both
        detected as clearly wrong once cross-checked against the shared
        Phase1 baseline (phase1_pipeline_summary.txt: label 6 expected 6
        applicable / 0 structural N/A, label 7 expected 5 applicable / 0
        structural N/A, i.e. NO domain gate was ever needed for either).

        FIX history: labels 6/7 must NOT use attacker.to in
        LIQUIDATION_CONTRACTS (that wrongly zeroed almost all gold 6/7).
        Their domain signal is structural payload shape, not `.to`:

          Label 6 — oracle-displacement detector fields on
            attacker_details.extra (h2_subtype / h2_classification /
            h3_self_liquidation / h4_gas_above_median) AND a real
            oracle_details.hash. Gas-only EIP-1559 metadata in `extra`
            is NOT enough (Phase 4 gold recovery: that let H1 =
            status==1 score 1.0 on every NFT mint and steal argmax).
          Label 7 — atomic-sandwich `extra.heuristics` payload present.

        Labels 3/4/5 KEEP their .to-based gate: their real detectors'
        candidate-finding IS a direct top-level .to check (mint contract /
        marketplace / auction proxy).
        """
        a = self._d(entry, 'attacker_details')
        v = self._d(entry, 'victim_details')
        a_to = self._n(a.get('to', ''))
        v_to = self._n(v.get('to', ''))

        if label == 3:
            return bool(a_to) and bool(v_to) and a_to in self.NFT_MINT_CONTRACTS and v_to in self.NFT_MINT_CONTRACTS
        if label == 4:
            return bool(v_to) and v_to in self.NFT_MARKETPLACES
        if label == 5:
            return bool(a_to) and a_to in self.AUCTION_PROXIES
        if label == 6:
            return self._has_label6_oracle_liquidation_context(entry)
        if label == 7:
            a_extra = a.get('extra', {}) or {}
            heur = a_extra.get('heuristics', {}) or {}
            return bool(heur)
        return True  # labels 0/1/2 have no domain gate here

    def __init__(self):
        self.common_dex_routers = {
            '0xe592427a0aece92de3edee1f18e0157c05861564',  # Uniswap V3
            '0x7a250d5630b4cf539739df2c5dacb4c659f2488d',  # Uniswap V2
            '0xd9e1ce17f2641f24ae83637ab66a2cca9c378b9f',  # SushiSwap
            '0x1111111254fb6c44bac0bed2854e76f90643097d',  # 1inch
            '0x6d313883c6db5ea58bdd5546f403f1fe27e92690',  # Uniswap v1
            '0x0e936b11c2e7b601055e58c7e32417187af4de4a',  # Bancor v1
        }

    # ========================================================================
    # SHARED LOW-LEVEL UTILITIES (field access, address extraction, etc.)
    # ========================================================================

    @staticmethod
    def _n(s):
        """Normalize a string: lowercase, stripped. Empty-safe."""
        return (s or '').strip().lower()

    @staticmethod
    def _d(entry, key):
        """Get entry[key] as a dict, defensively. Handles list-wrapped dicts."""
        v = entry.get(key, {}) if isinstance(entry, dict) else {}
        if isinstance(v, list):
            return v[0] if v and isinstance(v[0], dict) else {}
        return v if isinstance(v, dict) else {}

    @staticmethod
    def _num(val, default=0):
        """
        Coerce a possibly-string-typed numeric field (value, gasPrice,
        gasUsed, gas, transactionIndex, blockNumber, etc.) to int.

        BUGFIX (Phase 2 cross-label diagnostic): fields such as
        attacker_details['value'] are stored as decimal strings (e.g.
        "1000000000000000000") for some labels -- confirmed on label 1
        (insertion) -- while other labels store the same field as a
        native int. Phase 1 never exercised this inconsistency because
        it only ever ran each label's checker against that label's own
        entries. Phase 2 requires every entry to be scored against every
        label's checker (cross-label joint scoring), which is what
        surfaced this: analyze_label_5's minimum_increment_match
        computation threw TypeError ('>' not supported between instances
        of 'str' and 'int') when evaluating label-1 entries.

        This helper centralizes the fix so it applies at every numeric
        field-read site across all 8 labels' heuristics, not just the
        one where it was first discovered -- the same inconsistency could
        surface on any other label pairing since the underlying data
        issue (inconsistent typing of numeric fields across labels) is
        not specific to label 5.

        Returns `default` (not a raised exception) if the value cannot
        be coerced at all (e.g. None, empty string, or a genuinely
        malformed value) -- mirrors the existing defensive-access style
        used throughout this file (see _n, _d).
        """
        if val is None:
            return default
        if isinstance(val, bool):
            # bool is a subclass of int in Python -- guard against True/False
            # silently behaving as 1/0 if a boolean ever ends up in a numeric
            # field by mistake elsewhere in the pipeline.
            return default
        if isinstance(val, int):
            return val
        if isinstance(val, float):
            return int(val)
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return default
            try:
                if s.lower().startswith('0x'):
                    return int(s, 16)
                return int(s)
            except (ValueError, TypeError):
                return default
        return default

    def extract_addresses_from_input(self, input_hex):
        """
        Extract ABI-encoded addresses from calldata. Each ABI parameter word
        is 32 bytes (64 hex chars); a right-aligned address occupies the
        last 20 bytes (40 hex chars) with 12 leading zero bytes (24 hex
        chars) of padding.

        BUGFIX: the original implementation (ported from heuristic_checker.py)
        advanced the scan window by 2 hex chars (1 byte) instead of 64 hex
        chars (32 bytes / one full ABI word). That made it re-scan
        misaligned, overlapping byte windows across the entire calldata
        blob, manufacturing hundreds of spurious non-address "addresses"
        from arbitrary byte offsets (confirmed via diagnostic_check.py —
        e.g. '0x0000000000000000000005850000000000000000' style garbage,
        41-42 hex chars long instead of the required 40). Fixed here to
        stride by full 32-byte words, matching actual ABI encoding.

        Also starts the scan AFTER the 4-byte function selector, since the
        selector itself is not part of any 32-byte parameter word and was
        previously being included in the scan range (harmless once striding
        is correct, but excluded here for correctness/clarity).
        """
        if not input_hex or input_hex == '0x':
            return set()
        clean = input_hex[2:] if input_hex.startswith('0x') else input_hex
        clean = clean[8:]  # skip 4-byte (8 hex char) function selector
        addresses = set()
        padding = '0' * 24
        word_len = 64  # 32 bytes per ABI word
        for i in range(0, len(clean) - word_len + 1, word_len):
            chunk = clean[i:i + word_len]
            if len(chunk) != word_len:
                break
            if chunk[:24] == padding:
                addr = chunk[24:]
                if len(addr) == 40 and addr != '0' * 40 and addr != 'f' * 40:
                    addresses.add(('0x' + addr).lower())
        return addresses

    def calculate_ngram_overlap_95pct(self, input1, input2):
        """
        Reimplements Torres et al.'s ACTUAL candidate pre-filter (displacement
        detector, analyze_block_range): interleaved 4-byte n-grams with a
        1-BYTE (2 hex char) offset/stride -- NOT the non-overlapping 8-hex-char
        stride used by Heuristic 3's length-ratio check. Verbatim from the
        paper: "split the input bytes of each transaction into n-grams of 4
        bytes with an offset of 1 byte and check whether at least 95% of the
        n-grams match with n-grams of previous transaction inputs... We use
        interleaved n-grams because the input of a copied transaction might
        be included at any position in the attacker's input."

        This is a DIFFERENT, stricter/more tolerant measurement than plain
        substring containment (check_input_containment): interleaved n-grams
        can detect a genuine copy even if the victim's bytes are NOT a
        contiguous substring of the attacker's input (e.g. if the attacker's
        wrapper contract inserts command-and-control bytes in the MIDDLE of
        the copied payload, not just before/after it). Since your dataset
        was constructed using this exact mechanism as a hardcoded detection
        condition, this is the correct measurement to reproduce for auditing
        those entries -- plain substring containment is a stricter, different
        condition and can under-count genuine matches that this method would
        have caught.

        Returns the fraction of the SHORTER transaction's n-grams that are
        found anywhere in the LONGER transaction's n-gram set (order-
        independent, matching the Bloom filter's set-membership semantics --
        a Bloom filter only ever answers "have I seen this n-gram before,"
        not "at what position").
        """
        if not input1 or not input2 or input1 == '0x' or input2 == '0x':
            return 0.0
        hex1 = input1[2:] if input1.startswith('0x') else input1
        hex2 = input2[2:] if input2.startswith('0x') else input2
        if not hex1 or not hex2:
            return 0.0

        def ngrams_1byte_offset(hex_str):
            # 4-byte n-gram = 8 hex chars; offset of 1 byte = 2 hex chars
            n = 8
            step = 2
            return [hex_str[i:i + n] for i in range(0, len(hex_str) - n + 1, step)]

        grams1 = ngrams_1byte_offset(hex1)
        grams2 = ngrams_1byte_offset(hex2)
        if not grams1 or not grams2:
            return 0.0

        shorter_grams, longer_grams = (grams1, grams2) if len(grams1) <= len(grams2) else (grams2, grams1)
        longer_set = set(longer_grams)
        matched = sum(1 for g in shorter_grams if g in longer_set)
        return matched / len(shorter_grams)

    def check_ngram_match_95pct(self, input1, input2):
        """True if >= 95% of the shorter input's interleaved n-grams are
        found in the longer input's n-gram set, per the paper's exact
        candidate pre-filter threshold."""
        return self.calculate_ngram_overlap_95pct(input1, input2) >= 0.95

    def calculate_input_similarity(self, input1, input2):
        """
        BUGFIX: previously computed a 4-byte-sequence SET-INTERSECTION ratio
        (|common chunks| / |attacker chunks|), which is NOT what Torres et
        al.'s actual reference implementation computes. Verified against the
        real source (analyze_block_range in their displacement detector):

            if input != memoized_input and input in memoized_input:
                ...
                memoized_input_4_bytes = len([memoized_input[k:k+8] for k in range(0, len(memoized_input), 8)])
                input_4_bytes = len([input[k:k+8] for k in range(0, len(input), 8)])
                proportion = input_4_bytes / memoized_input_4_bytes
                if proportion > 0.25:

        The REAL check is two-stage, and the "proportion" is only ever
        computed AFTER exact substring containment has already been
        confirmed (`input in memoized_input`). Once containment holds,
        `proportion` reduces to a simple LENGTH RATIO of the shorter
        (later/current, `input`) transaction's hex length to the longer
        (earlier/memoized) transaction's hex length -- NOT an independent
        chunk-overlap computation. It is a floor on how much of the earlier
        transaction's data the later one must "use up" via containment, not
        a separate similarity signal in its own right.

        NOTE: this is Heuristic 3 (the FINAL validation length-ratio check),
        distinct from the paper's 95% interleaved n-gram PRE-FILTER used to
        find candidate pairs in the first place (see
        calculate_ngram_overlap_95pct / check_ngram_match_95pct above for
        that separate, earlier-stage measurement).

        This function now returns that length ratio directly (a float in
        [0, 1] when containment holds, else 0.0), matching the paper's
        actual arithmetic. Callers must gate on check_input_containment()
        FIRST (matching `input in memoized_input`) before this ratio is
        meaningful -- see analyze_label_0, which now enforces this ordering
        explicitly rather than treating the two as independent heuristics.
        """
        if not input1 or not input2 or input1 == '0x' or input2 == '0x':
            return 0.0
        hex1 = input1[2:] if input1.startswith('0x') else input1
        hex2 = input2[2:] if input2.startswith('0x') else input2
        if not hex1 or not hex2:
            return 0.0
        # containment must hold for this ratio to carry the paper's intended
        # meaning; compute defensively regardless, but callers gate on it
        longer, shorter = (hex1, hex2) if len(hex1) >= len(hex2) else (hex2, hex1)
        if shorter not in longer:
            return 0.0
        chunks_shorter = len([shorter[k:k + 8] for k in range(0, len(shorter), 8)])
        chunks_longer = len([longer[k:k + 8] for k in range(0, len(longer), 8)])
        if chunks_longer == 0:
            return 0.0
        return chunks_shorter / chunks_longer

    def check_input_containment(self, victim_input, attacker_input):
        """
        Exact substring containment: victim_input must be a substring of
        attacker_input, and the two must not be byte-identical -- matching
        the paper's exact gate: `input != memoized_input and input in
        memoized_input`, where the current/later tx's input (victim, in
        this checker's role assignment) is checked against the earlier-seen
        (attacker/front-runner) tx's input.
        """
        if not victim_input or not attacker_input:
            return False
        v = victim_input[2:] if victim_input.startswith('0x') else victim_input
        a = attacker_input[2:] if attacker_input.startswith('0x') else attacker_input
        if not v or not a or v == a:
            return False
        return v in a

    def _pairs_from_token_transfers(self, details):
        transfers = details.get('token_transfers', []) if isinstance(details, dict) else []
        pairs = set()
        for tr in transfers:
            if not isinstance(tr, dict):
                continue
            sender = self._n(tr.get('from'))
            receiver = self._n(tr.get('to')) or self._n((tr.get('rawContract') or {}).get('address'))
            if sender:
                pairs.add((sender, receiver))
        return pairs

    def check_different_senders(self, a_details, v_details):
        """Universal concept. Returns bool. Caller decides when this is N/A."""
        a_from = self._n(a_details.get('from', ''))
        v_from = self._n(v_details.get('from', ''))
        if a_from and v_from:
            return a_from != v_from
        # Fallback via token transfers
        a_pairs = self._pairs_from_token_transfers(a_details)
        v_pairs = self._pairs_from_token_transfers(v_details)
        a_senders = {p[0] for p in a_pairs}
        v_senders = {p[0] for p in v_pairs}
        if a_senders and v_senders:
            return len(a_senders & v_senders) == 0
        return False

    def check_different_receivers(self, a_details, v_details):
        """
        Direct field comparison first (a.to vs v.to), then fallback to
        token-transfer-derived addresses if either direct field is empty.

        BUGFIX: the fallback previously only extracted the transfer `to`
        field. The original baseline checker's fallback (_extract_address_
        from_transfers, mode='contract') pulls BOTH the token contract
        address (rawContract.address) AND the transfer `to` field into the
        same comparison set -- a deliberately loose "receiver-ish" set,
        since either can represent where value/ownership ultimately went
        depending on transfer shape. This didn't change label 0's current
        100% result (direct `to` field was always populated in practice),
        but is a real, latent discrepancy from the original now fixed to
        match it exactly.
        """
        a_to = self._n(a_details.get('to', ''))
        v_to = self._n(v_details.get('to', ''))
        if a_to and v_to:
            return a_to != v_to
        a_pairs = self._pairs_from_token_transfers(a_details)
        v_pairs = self._pairs_from_token_transfers(v_details)
        a_recv = {p[1] for p in a_pairs if p[1]}
        v_recv = {p[1] for p in v_pairs if p[1]}
        # ALSO include the token contract address itself, matching the
        # original's 'contract' mode (rawContract.address OR transfer.to)
        a_transfers = a_details.get('token_transfers', []) or []
        v_transfers = v_details.get('token_transfers', []) or []
        for t in a_transfers:
            addr = (t.get('rawContract') or {}).get('address')
            if addr:
                a_recv.add(self._n(addr))
        for t in v_transfers:
            addr = (t.get('rawContract') or {}).get('address')
            if addr:
                v_recv.add(self._n(addr))
        if a_recv and v_recv:
            return len(a_recv & v_recv) == 0
        return False

    def check_attacker_before_victim(self, a_details, v_details):
        """Universal concept, forward ordering (Family A default)."""
        if a_details.get('blockNumber') is None or v_details.get('blockNumber') is None:
            return False
        a_block = self._num(a_details.get('blockNumber'))
        v_block = self._num(v_details.get('blockNumber'))
        a_idx = a_details.get('transactionIndex')
        v_idx = v_details.get('transactionIndex')
        if a_block < v_block:
            return True
        if a_block == v_block:
            if a_idx is None or v_idx is None:
                return False
            return self._num(a_idx) < self._num(v_idx)
        return False

    def check_attacker_after_victim(self, a_details, v_details):
        """INV variant — used only by label 5 (Reactive Overbid)."""
        if a_details.get('blockNumber') is None or v_details.get('blockNumber') is None:
            return False
        a_block = self._num(a_details.get('blockNumber'))
        v_block = self._num(v_details.get('blockNumber'))
        a_idx = a_details.get('transactionIndex')
        v_idx = v_details.get('transactionIndex')
        if a_block > v_block:
            return True
        if a_block == v_block:
            if a_idx is None or v_idx is None:
                return False
            return self._num(a_idx) > self._num(v_idx)
        return False

    def check_gas_price_higher(self, a_details, v_details):
        """
        Gas comparison operator: >= (not strict >), applied uniformly across
        all labels per explicit design decision. NOTE: the ORIGINAL baseline
        detectors for labels 0 and 1 use strict '>' (verified directly against
        heuristic_checker.py and the Torres et al. source), and label 4's real
        detector uses '>=' with an additional effective-gas OR-branch (coinbase
        bribe adjustment) not implemented here. This function intentionally
        unifies all labels to '>=' rather than replicating each detector's
        exact original operator, per user instruction, for consistency across
        the unified schema. This is a documented deviation from the original
        per-pattern detector implementations, not an oversight.
        """
        a_gas = self._num(a_details.get('gasPrice'))
        v_gas = self._num(v_details.get('gasPrice'))
        return a_gas > 0 and v_gas > 0 and a_gas >= v_gas

    # ========================================================================
    # FAMILY A — SHARED BASELINE-7 OVERLAY (labels 0, 3, 4)
    # Label 6 was removed from Family A — see analyze_label_6 for rationale;
    # it has no victim_details-based comparison structure.
    # Applied uniformly across the family. N/A per the mapping table.
    # ========================================================================

    def _overlay_family_a(self, entry, label):
        """
        Returns the baseline-7 overlay dict for a Family A entry.
        `label` determines which cells are None (structurally inapplicable)
        per the finalized mapping table.
        """
        a = self._d(entry, 'attacker_details')
        v = self._d(entry, 'victim_details')

        # Label 6 no longer reaches this function at all. Keep this defensive
        # check for any Family A entry whose victim transaction is missing.
        v_is_empty = not v.get('hash')

        overlay = {}

        # different_senders — applicable to 0, 3, 4. Label 6 no longer
        # reaches this function; its oracle-based H3 is in its own overlay.
        if v_is_empty:
            overlay['different_senders'] = None
        else:
            overlay['different_senders'] = self.check_different_senders(a, v)

        # attacker_before_victim — applicable to 0, 3, 4. Label 6 no longer
        # reaches this function; its oracle-specific ordering check is in
        # its own overlay.
        if v_is_empty:
            overlay['attacker_before_victim'] = None
        else:
            overlay['attacker_before_victim'] = self.check_attacker_before_victim(a, v)

        # gas_price_higher is live for 0/3/4. Label 6 no longer reaches this
        # function; its corresponding H4 is in its own overlay.
        if v_is_empty:
            overlay['gas_price_higher'] = None
        else:
            overlay['gas_price_higher'] = self.check_gas_price_higher(a, v)

        # victim_transaction_failed is applicable to 0/3/4 when victim data
        # exists. Label 6 no longer reaches this function.
        if v_is_empty:
            overlay['victim_transaction_failed'] = None
        else:
            v_status = v.get('status', 1)
            overlay['victim_transaction_failed'] = (v_status == 0)

        # input_containment_primary / input_similarity_25pct — N/A for
        # label 3 (mint calldata isn't "copied" the way a buy order is).
        # Label 6 no longer reaches this function.
        # ALSO N/A for label 4 as of the diagnostic investigation: confirmed
        # via word-by-word calldata breakdown (diagnostic_check.py) that this
        # metric is structurally unsuited to marketplace calldata shape —
        # attacker/victim calldata is byte-identical except for the buyer's
        # own embedded address (breaks substring containment) and the 4-byte
        # chunking window doesn't align with 32-byte ABI word boundaries
        # (suppresses similarity even when structurally near-identical).
        # This is a genuine 0% at full dataset scale (0/2371), not noise —
        # reclassified from real-False to N/A because the 0% reflects a
        # mismatch between measurement and calldata format, not evidence
        # that displacement-style copying doesn't occur in NFT buys.
        if label in (3, 4) or v_is_empty:
            overlay['input_containment_primary'] = None
            overlay['input_similarity_25pct'] = None
        else:
            v_input = v.get('input', '')
            a_input = a.get('input', '')
            containment = self.check_input_containment(v_input, a_input)
            overlay['input_containment_primary'] = containment
            # input_similarity_25pct is only meaningful once containment
            # holds -- per the real reference implementation, `proportion`
            # is computed AFTER `input in memoized_input` already passed.
            # If containment fails, the paper's logic never reaches the
            # proportion check at all, so this cell is False here (not
            # independently computed), matching the two-stage gate exactly.
            # Threshold is strict '>' per the source (`if proportion > 0.25`).
            if containment:
                sim = self.calculate_input_similarity(a_input, v_input)
                overlay['input_similarity_25pct'] = sim > 0.25
            else:
                overlay['input_similarity_25pct'] = False

        # different_receivers — applicable to LABEL 0 ONLY.
        #
        # BUGFIX (confirmed via different_receivers_diagnostic.py against the
        # full labeled dataset): for labels 3 and 4, different_receivers
        # (a.to != v.to) is the EXACT logical negation of both_target_nft_
        # contract (a.to == v.to) in 100.00% of cases where both are
        # applicable (1,005/1,005 genuine label-3 entries; 2,371/2,371
        # genuine label-4 entries -- zero exceptions). It contributes no
        # independent information for these two labels; it is the same
        # underlying fact (shared destination contract) restated with
        # inverted polarity. This also matches analyze_label_3's own
        # documented alias list, which explicitly does NOT include
        # different_receivers among the five heuristics it says are
        # faithfully represented by this overlay -- it was included here
        # only as an artifact of label 3/4 sharing this function with label
        # 0, never as an intended part of either label's real heuristic set.
        #
        # Phase 2's Monte Carlo search DID assign this heuristic real weight
        # for labels 3 (0.227) and 4 (0.087) prior to this fix -- expected,
        # since MC optimization has no way to detect that a candidate
        # heuristic is a deterministic function of another one already in
        # the model; it only sees that penalizing on it correlates with the
        # training labels, which it will, being the same signal restated.
        # REQUIRES a Phase 2 (and Phase 3 MI) re-run for labels 3 and 4 --
        # their weight vectors were calibrated against a 7-applicable-
        # heuristic denominator that no longer matches reality now that this
        # cell returns None for those two labels.
        #
        # Label 0 is UNCHANGED: no contradiction was found there (label 0
        # is not defined by attacker/victim sharing a single destination
        # contract the way 3/4 are), so different_receivers remains a real,
        # independently meaningful, fully scored heuristic for label 0 only.
        if v_is_empty or label in (3, 4):
            overlay['different_receivers'] = None
        else:
            overlay['different_receivers'] = self.check_different_receivers(a, v)

        # both_target_nft_contract / victim_marketplace_membership — NEW
        # overlay cells (Phase 2 label-3-vs-label-4 fix, SECOND attempt).
        # Exposes the same two source-verified checks used by the source
        # detector helpers in the scored overlay, and computes them
        # for BOTH labels 3 and 4 unconditionally, not gated to "only compute
        # for the label it was originally defined for". Verified against real
        # data: a genuine label-3 entry's victim.to is NOT in NFT_MARKETPLACES
        # (False, not None), and by symmetry a genuine label-4 entry's
        # victim.to does NOT equal its attacker.to in the same-specific-
        # minter-contract sense that defines label 3 (also expected False,
        # not None) -- both checks are well-defined regardless of which
        # label's entry is being scored, so both are populated for BOTH
        # labels 0/3/4-applicable entries here (kept None only when
        # v_is_empty, matching this function's existing convention, or for
        # label 0, where these NFT-specific checks are not meaningful at
        # all. Label 6 no longer reaches this function.
        if v_is_empty or label not in (3, 4):
            overlay['both_target_nft_contract'] = None
            overlay['victim_marketplace_membership'] = None
        else:
            overlay['both_target_nft_contract'] = (
                self._n(a.get('to', '')) == self._n(v.get('to', ''))
                if a.get('to') and v.get('to') else None
            )
            overlay['victim_marketplace_membership'] = (
                self._n(v.get('to', '')) in self.NFT_MARKETPLACES if v.get('to') else None
            )

        return overlay

    # ========================================================================
    # LABEL 6 — SOURCE-VERIFIED DETECTION HEURISTICS
    # Read from precomputed `extra` fields where the original detector
    # already evaluated them.
    # ========================================================================

    # Label-6-only detector fields. Presence of ANY of these (plus
    # oracle_details.hash) means oracle-displacement context, not merely
    # EIP-1559 gas metadata that many non-liquidation txs also carry.
    _LABEL6_CONTEXT_KEYS = (
        'h2_subtype',
        'h2_classification',
        'h3_self_liquidation',
        'h4_gas_above_median',
    )

    def _has_label6_oracle_liquidation_context(self, entry):
        """True iff this entry carries oracle-displacement detector payload.

        Verified on unified gold: 5,982/5,982 label-6 entries pass; 0/1,515
        mint (label 3) and 0/1,418 atomic-sandwich (label 7) pass.
        """
        a_extra = self._d(entry, 'attacker_details').get('extra', {}) or {}
        oracle = self._d(entry, 'oracle_details')
        has_liq_keys = any(
            a_extra.get(k) is not None for k in self._LABEL6_CONTEXT_KEYS
        )
        has_oracle = bool(oracle.get('hash'))
        return has_liq_keys and has_oracle

    def _native_gates_label_6(self, entry):
        a_extra = self._d(entry, 'attacker_details').get('extra', {}) or {}
        oracle = self._d(entry, 'oracle_details')

        # BUGFIX (Phase 4 diagnostics -- heuristic_sweep_diagnostic.py +
        # label0_label2_threshold_sweep.py context, same underlying finding
        # as different_receivers/both_target_nft_contract): H1 and H2 were
        # unconditionally computing a real True/False answer even when this
        # entry has NO genuine liquidation context at all (a_extra entirely
        # empty). H1 = "attacker tx status == 1" is true for almost any
        # successful transaction, liquidation or not; H2's `in (...)` check
        # on a missing key silently evaluates to False rather than "we
        # don't know because there's no h2_subtype data here at all." On
        # the curated Phase 1/2/3 labeled population this was harmless --
        # every entry reaching this function was already a confirmed
        # liquidation by construction. On the unlabeled dataset (no
        # liquidation-specific fields populated for the ~188K non-
        # liquidation entries), this silently produced non-None answers
        # for H1 (and occasionally H2) on entries with ZERO real liquidation
        # evidence -- confirmed via heuristic_sweep_diagnostic.py: 188,566
        # entries showed 0 applicable heuristics for label 6, but a
        # remaining ~77 showed exactly 2 applicable (H1 always, H2
        # sometimes), consistent with this exact bug.
        #
        # SECOND BUGFIX (gold-label recovery, 27 July 2026): requiring only
        # `if not a_extra` was still too weak. NFT mint (label 3) and other
        # non-liquidation entries often carry non-empty EIP-1559 gas
        # metadata in attacker_details.extra, so H1 fired as status==1 and
        # produced score 1.0 from a single applicable heuristic -- stealing
        # argmax from true label 3 (all 1,515) and tying/beating true label
        # 7 (all 1,418). Require oracle-displacement detector fields +
        # oracle_details.hash instead (see
        # _has_label6_oracle_liquidation_context).
        if not self._has_label6_oracle_liquidation_context(entry):
            return {
                'H1_successful_liquidation': None,
                'H2_position_liquidatable_prior': None,
                'H2_classification': None,
                'H2_subtype': None,
                'H3_not_self_liquidation': None,
                'H4_gas_above_median': None,
                'H5_oracle_asset_matches_liquidation': None,
                'oracle_before_liquidator': None,
            }

        gates = {}
        # H1 — successful liquidation (guaranteed by Phase 1 collection, but
        # verify defensively against attacker tx status). Only reached when
        # oracle-displacement detector context is present (not mere gas
        # metadata in extra).
        a_details = self._d(entry, 'attacker_details')
        gates['H1_successful_liquidation'] = (a_details.get('status') == 1)

        # H2 — position liquidatable prior / block-state classification
        #
        # BUGFIX: previously computed as `(h2_class == 'FRONT_RUNNING') or
        # (h2_subtype == 'BLOCK_STATE')`. This conflated two DIFFERENT,
        # orthogonal classifications: h2_classification describes whether
        # this case IS a front-running instance at all (a broader label),
        # while h2_subtype specifically distinguishes NETWORK_STATE (already
        # liquidatable in a prior block) from BLOCK_STATE (became
        # liquidatable via the same-block oracle update). H2's actual claim
        # -- "the position was liquidatable prior to this block" -- is true
        # for BOTH subtypes by construction (that's what qualified the entry
        # for this dataset in the first place), so this gate should reflect
        # subtype presence alone, not be OR'd with an unrelated field that
        # can be True/False independently of subtype.
        #
        # SECOND BUGFIX (this pass): if h2_subtype is missing (None) even
        # though a_extra itself is non-empty, that means this entry's H2
        # field genuinely was never populated -- `None in (...)` would
        # silently evaluate to False (a real claim: "not liquidatable"),
        # when the honest answer is "we don't know." Explicitly return None
        # in that case instead of letting the `in` check decide for us.
        h2_class = a_extra.get('h2_classification')
        h2_subtype = a_extra.get('h2_subtype')
        if h2_subtype is None:
            gates['H2_position_liquidatable_prior'] = None
        else:
            gates['H2_position_liquidatable_prior'] = h2_subtype in ('NETWORK_STATE', 'BLOCK_STATE')
        gates['H2_classification'] = h2_class  # informational only; filtered before scoring
        gates['H2_subtype'] = h2_subtype  # informational only; filtered before scoring

        # H3 — not a self-liquidation (this label's version of different_senders)
        h3_self_liq = a_extra.get('h3_self_liquidation')
        gates['H3_not_self_liquidation'] = (h3_self_liq is False) if h3_self_liq is not None else None

        # H4 — gas above block median (this label's version of gas_price_higher)
        gates['H4_gas_above_median'] = a_extra.get('h4_gas_above_median')

        # H5 — oracle asset relevance (REAL GATE added post-diagnostic).
        # Attached AnswerUpdated must be for the liquidated collateral/debt
        # asset, not merely the nearest oracle update of any kind. Stored on
        # oracle_details.extra by align_liquidation_dataset.py. Every
        # CONFIRMED aligned entry should be True by construction.
        oracle_extra = oracle.get('extra', {}) or {}
        asset_match = oracle_extra.get('oracle_asset_matches_liquidation')
        gates['H5_oracle_asset_matches_liquidation'] = (
            asset_match if isinstance(asset_match, bool) else None
        )

        # oracle_before_liquidator — SIMPLIFIED per user decision: this is
        # now just "does the oracle transaction precede the attacker's
        # liquidation transaction," full stop, regardless of same-block vs.
        # different-block (h2_subtype). 
        #
        # PREVIOUS VERSION gated this on h2_subtype == 'BLOCK_STATE' only,
        # treating same-block ordering as the sole meaningful question and
        # returning None for every NETWORK_STATE entry (a prior-block oracle
        # update). Diagnostic against the full 11,072-entry dataset showed
        # this gate was needlessly narrow: 100% of ALL entries (NETWORK_STATE
        # included) have oracle_delta_blocks > 0 (range 1-5, never 0 or
        # negative) -- meaning the oracle update precedes the liquidation in
        # every single case, not just the BLOCK_STATE subset. The user
        # confirmed the intended heuristic is simply "we have an oracle txn
        # followed by an attacker txn," not a same-block-only question.
        #
        # Reads oracle_delta_blocks directly (already signed/precomputed by
        # the detector) rather than re-deriving from raw block/index fields,
        # consistent with the "trust the detector's own precomputed
        # classification" principle applied elsewhere in this function.
        delta = oracle_extra.get('oracle_delta_blocks')
        oracle_same_block = oracle_extra.get('oracle_same_block')
        if oracle.get('hash') and delta is not None:
            gates['oracle_before_liquidator'] = (delta > 0) or (oracle_same_block is True and (
                self._num(oracle.get('transactionIndex'), -1) < self._num(a_details.get('transactionIndex'), -1)
            ))
        elif oracle.get('hash') and oracle_same_block is True:
            gates['oracle_before_liquidator'] = (
                self._num(oracle.get('transactionIndex'), -1) < self._num(a_details.get('transactionIndex'), -1)
            )
        else:
            gates['oracle_before_liquidator'] = None

        return gates

    # ========================================================================
    # LABEL 7 — SOURCE-VERIFIED DETECTION HEURISTICS
    # Read from precomputed `extra`, as evaluated by the atomic detector.
    # ========================================================================

    def _native_gates_label_7(self, entry):
        a_extra = self._d(entry, 'attacker_details').get('extra', {}) or {}
        heur = a_extra.get('heuristics', {}) or {}

        # H1–H4: structural sandwich gates (swap + liq + collateral + order).
        # H7: not already liquidatable at B_{i-1} (REAL GATE — rejects
        # FRONT_RUNNING). H5 round-trip / H6 repayment-route remain
        # informational / tiering only and are intentionally omitted here.
        gates = {
            'H1_swap_event': heur.get('H1_swap_event'),
            'H2_liq_event': heur.get('H2_liq_event'),
            'H3_collateral_in_swap': heur.get('H3_collateral_in_swap'),
            'H4_swap_before_liq': heur.get('H4_swap_before_liq'),
            'H7_not_already_liquidatable': heur.get('H7_not_already_liquidatable'),
        }
        # Informational only (mirrors label-6 H2 classification); filtered
        # before the scored overlay is returned.
        h7_class = heur.get('h7_hf_classification')
        if h7_class is None:
            h7_class = a_extra.get('hf_classification')
        gates['H7_hf_classification'] = h7_class
        return gates

    # ========================================================================
    # LABEL 3 / LABEL 4 — SOURCE DETECTOR CHECKS
    # Unlike 6/7, these were NOT found precomputed in `extra` in the sample
    # entries reviewed (only input_selector / gas fields were present) —
    # so these ARE recomputed here from the raw entry, using the same
    # logic documented in NFT_pipeline_summary.txt. This is the one area
    # where source-check recomputation (not extraction) is necessary.
    # ========================================================================

    def _native_gates_label_3(self, entry):
        """
        Mint Sniping — core gates per verify_mint_pair() in
        phase3_only_mint_detector.py (verified against source directly):
          1. different_senders        : attacker.from != victim.from
          2. both_target_nft_contract  : attacker.to == victim.to (DIRECT
             field comparison — NOT a token_transfers overlap check. The
             prior implementation used token_transfers overlap as a proxy,
             which returns N/A whenever the victim tx failed and emitted no
             transfer logs — i.e. for ~100% of entries, since victim_failed
             is itself a core gate here. Fixed to match the detector exactly.)
          3. victim_failed_mint        : victim.status == 0
          4. attacker_before_victim    : cross-block (victim_block > attacker_block)
             OR same-block with victim.transactionIndex > attacker.transactionIndex
          5. gas_ordering_confirmed    : attacker_gas >= victim_gas (both > 0)
             — NOTE: uses >= not strict >, per the detector's own comment
             ("Torres et al. H2 NFT-adapted: >= not strict >"). This is a
             genuinely different operator than the overlay's gas_price_higher
             (strict >), kept as a separate named gate rather than reused.
        """
        a = self._d(entry, 'attacker_details')
        v = self._d(entry, 'victim_details')

        gates = {
            'different_senders': self.check_different_senders(a, v),
            'both_target_nft_contract': (
                self._n(a.get('to', '')) == self._n(v.get('to', ''))
                if a.get('to') and v.get('to') else None
            ),
            'victim_failed_mint': (v.get('status') == 0) if v.get('hash') else None,
            'attacker_before_victim': self.check_attacker_before_victim(a, v),
        }

        a_gas = self._num(a.get('gasPrice'))
        v_gas = self._num(v.get('gasPrice'))
        gates['gas_ordering_confirmed'] = (a_gas > 0 and v_gas > 0 and a_gas >= v_gas)

        return gates

    NFT_MARKETPLACES = {
        "0x7be8076f4ea4a4ad08075c2508e481d6c946d12b",  # OpenSea Wyvern v1
        "0x7f268357a8c2552623316e2562d90e642bb538e5",  # OpenSea Wyvern v2
        "0x00000000006c3852cbef3e08e8df289169ede581",  # OpenSea Seaport 1.1
        "0x00000000000006c7676171937c444f6bde3d6282",  # OpenSea Seaport 1.2
        "0x0000000000000ad24e80fd803c6ac37206a45f15",  # OpenSea Seaport 1.3
        "0x00000000000001ad428e4906ae43d8f9852d0dd6",  # OpenSea Seaport 1.4
        "0x00000000000000adc04c56bf30ac9d3c0aaf14dc",  # OpenSea Seaport 1.5
        "0x59728544b08ab483533076417fbbb2fd0b17ce3a",  # LooksRare Exchange v1
        "0x74312363e45dcaba76c59ec49a7aa8a65a67eed3",  # X2Y2 Exchange
    }

    def _native_gates_label_4(self, entry):
        """
        Buy Displacement — core gates per verify_attacker_tx() in
        phase3_only_displacement_detector.py (verified against source):
          1. different_senders             : attacker.from != victim.from
          2. attacker_before_victim         : cross-block by construction,
             or same-block with attacker.transactionIndex < victim.transactionIndex
          3. victim_marketplace_membership  : victim.to in NFT_MARKETPLACES
             (REPLACES a previously-invented 'same_token_id' gate that did
             not correspond to any real check in the source detector —
             confirmed by direct code read: core check #3 is marketplace
             membership, not a token_id/contract match.)
          4. gas_ordering_confirmed         : attacker_gas >= victim_gas
             (both > 0). NOTE: the real detector's full gas check is
             h_gas_price_higher() OR an effective-gas-with-Flashbots-bribe
             check requiring block coinbase/miner data not available in this
             checker's inputs — only the nominal-gas half is reproduced here.
          5. victim_failed                  : victim.status == 0

          NOT reproduced here (documented limitation): the source detector
          treats gas ordering as N/A for cross-block pairs ("H2 is
          structurally inapplicable" when attacker already succeeded in an
          earlier block before victim even submitted) — this checker's gas
          gate does not yet distinguish cross-block from same-block pairs,
          so it may report False rather than N/A for legitimate cross-block
          detections. Flagged as a known simplification, not silently fixed,
          since correcting it requires attacker_block/victim_block fields
          not consistently available in attacker_details/victim_details as
          currently structured.
        """
        a = self._d(entry, 'attacker_details')
        v = self._d(entry, 'victim_details')

        gates = {
            'different_senders': self.check_different_senders(a, v),
            'attacker_before_victim': self.check_attacker_before_victim(a, v),
            'victim_marketplace_membership': (
                self._n(v.get('to', '')) in self.NFT_MARKETPLACES if v.get('to') else None
            ),
            'victim_failed': (v.get('status') == 0) if v.get('hash') else None,
        }

        a_gas = self._num(a.get('gasPrice'))
        v_gas = self._num(v.get('gasPrice'))
        gates['gas_ordering_confirmed'] = (a_gas > 0 and v_gas > 0 and a_gas >= v_gas)

        return gates

    # ========================================================================
    # LABEL 0 — the baseline-7 is its complete scored heuristic set.
    # ========================================================================

    def analyze_label_0(self, entry):
        return {
            'native_gates': {},
            'overlay_heuristics': self._overlay_family_a(entry, label=0),
        }

    def analyze_label_3(self, entry):
        # All five source-detector checks are already represented by
        # identical predicates in the Family A overlay:
        # different_senders, attacker_before_victim,
        # both_target_nft_contract, victim_transaction_failed
        # (= victim_failed_mint), and gas_price_higher
        # (= gas_ordering_confirmed; both use >=). Do not duplicate them
        # under aliases, which would double-weight the same evidence.
        return {
            'native_gates': {},
            'overlay_heuristics': self._overlay_family_a(entry, label=3),
        }

    def analyze_label_4(self, entry):
        # All five source-detector checks are already represented by
        # identical predicates in the Family A overlay:
        # different_senders, attacker_before_victim,
        # victim_marketplace_membership, victim_transaction_failed
        # (= victim_failed), and gas_price_higher
        # (= gas_ordering_confirmed; both use >=).
        return {
            'native_gates': {},
            'overlay_heuristics': self._overlay_family_a(entry, label=4),
        }

    def analyze_label_6(self, entry):
        # Standalone attacker-vs-oracle structure: its complete real
        # detection set is scored directly. Classification/subtype strings
        # are informational metadata, not boolean/tri-state heuristics.
        gates = self._native_gates_label_6(entry)
        overlay = {
            k: v for k, v in gates.items()
            if k not in ('H2_classification', 'H2_subtype')
        }
        return {
            'native_gates': {},
            'overlay_heuristics': overlay,
        }

    # ========================================================================
    # LABEL 1 — INSERTION (Family B, standalone). Ported from the existing
    # heuristic_checker.py logic (verified against that file directly).
    # No baseline-7 overlay applies (not a Family A member).
    # ========================================================================

    def check_same_attacker_address(self, a_details, p_details):
        a_pairs = self._pairs_from_token_transfers(a_details)
        p_pairs = self._pairs_from_token_transfers(p_details)
        if a_pairs and p_pairs:
            return bool(a_pairs & p_pairs)
        a_from = self._n(a_details.get('from', ''))
        a_to = self._n(a_details.get('to', ''))
        p_from = self._n(p_details.get('from', ''))
        p_to = self._n(p_details.get('to', ''))
        return bool(a_from and p_from and a_from == p_from and a_to and p_to and a_to == p_to)

    def check_trading_pair_identity(self, a_transfers, v_transfers, p_transfers):
        if not a_transfers or not v_transfers or not p_transfers:
            return False
        a_t = {(t.get('rawContract') or {}).get('address', '').lower() for t in a_transfers}
        v_t = {(t.get('rawContract') or {}).get('address', '').lower() for t in v_transfers}
        p_t = {(t.get('rawContract') or {}).get('address', '').lower() for t in p_transfers}
        return bool(a_t & v_t & p_t)

    def check_transaction_ordering(self, a_block, a_idx, v_block, v_idx, p_block, p_idx):
        if a_block is None or v_block is None or p_block is None:
            return False
        if a_block < v_block < p_block:
            return True
        if a_block == v_block == p_block:
            return a_idx is not None and v_idx is not None and p_idx is not None and a_idx < v_idx < p_idx
        if a_block == v_block and p_block > v_block:
            return a_idx is not None and v_idx is not None and a_idx < v_idx
        if a_block < v_block and v_block == p_block:
            return v_idx is not None and p_idx is not None and v_idx < p_idx
        return False

    def check_spatial_proximity_6_6(self, a_block, a_idx, v_block, v_idx, p_block, p_idx):
        if None in (a_block, v_block, p_block, a_idx, v_idx, p_idx):
            return False
        BLOCK_SIZE = 300
        if a_block == v_block:
            v_ok = a_idx < v_idx
        else:
            v_ok = 0 < ((v_block * BLOCK_SIZE + v_idx) - (a_block * BLOCK_SIZE + a_idx)) <= 6
        if v_block == p_block:
            p_ok = v_idx < p_idx
        else:
            p_ok = 0 < ((p_block * BLOCK_SIZE + p_idx) - (v_block * BLOCK_SIZE + v_idx)) <= 6
        return v_ok and p_ok

    def calculate_token_amount_similarity(self, transfers1, transfers2):
        """
        Torres et al. H2 (verbatim): "The number of tokens bought by EA1 must
        be similar to the number of tokens sold by EA2... the difference
        between token amount aA1 of EA1 and token amount aA2 of EA2 cannot
        be more than 1%."

        Torres defines a transfer event as E = (s, r, a, c, h, i, g) — ONE
        sender, ONE receiver, ONE amount `a`, ONE token contract `c`. H2
        compares a SPECIFIC EA1 transfer event's amount against a SPECIFIC
        EA2 transfer event's amount for the SAME token contract `c` — not an
        aggregate of every transfer a transaction happens to contain.

        BUGFIX vs. previous implementation: the prior version summed all
        transfers sharing a token address into one total per transaction,
        then compared sums. That is not H2 as written — it can dilute or
        mismatch the real EA1<->EA2 pair when a transaction contains several
        transfer events for the same token (e.g. multi-hop router transfers,
        fee transfers), which the paper's single-event model does not intend
        to conflate. This version compares INDIVIDUAL transfer events
        directly, matching the paper's definition: for each token contract
        present in both EA1 and EA2, check every (EA1 event, EA2 event) pair
        sharing that contract; True if ANY such pair has amounts within 1%
        of each other (matching the paper's existential framing — "there
        exist three events Ea1, Ev, Ea2 for which the heuristics hold").

        Returns True/False (not a ratio) to mirror H2's binary pass/fail
        nature in the paper — kept as a float-returning helper is no longer
        appropriate once matched to individual events, so this now returns
        bool directly. Callers checking `>= 0.99` on this function's output
        must be updated accordingly (see analyze_label_1).
        """
        if not transfers1 or not transfers2:
            return False

        # Group individual (not summed) transfer amounts by token contract
        by_token_1 = {}
        for tr in transfers1:
            addr = (tr.get('rawContract') or {}).get('address', '').lower()
            if not addr:
                continue
            try:
                val = int(tr.get('value', 0) or 0)
            except (ValueError, TypeError):
                continue
            by_token_1.setdefault(addr, []).append(val)

        by_token_2 = {}
        for tr in transfers2:
            addr = (tr.get('rawContract') or {}).get('address', '').lower()
            if not addr:
                continue
            try:
                val = int(tr.get('value', 0) or 0)
            except (ValueError, TypeError):
                continue
            by_token_2.setdefault(addr, []).append(val)

        common_tokens = set(by_token_1) & set(by_token_2)
        if not common_tokens:
            return False

        # Existential check per Torres's framing: True if ANY individual
        # EA1 transfer event and ANY individual EA2 transfer event, for a
        # shared token contract, are within 1% of each other.
        for tok in common_tokens:
            for v1 in by_token_1[tok]:
                for v2 in by_token_2[tok]:
                    if v1 <= 0 or v2 <= 0:
                        continue
                    diff_pct = abs(v1 - v2) / max(v1, v2)
                    if diff_pct <= 0.01:  # Torres's exact 1% threshold
                        return True
        return False

    def check_trading_pair_subset(self, a_transfers, v_transfers, a_input='', v_input=''):
        a_pairs = {(t.get('rawContract') or {}).get('address', '').lower() for t in a_transfers if (t.get('rawContract') or {}).get('address')}
        v_pairs = {(t.get('rawContract') or {}).get('address', '').lower() for t in v_transfers if (t.get('rawContract') or {}).get('address')}
        if a_pairs and v_pairs:
            return bool(a_pairs & v_pairs)
        if a_input or v_input:
            if not a_pairs and a_input:
                a_pairs = self.extract_addresses_from_input(a_input)
            if not v_pairs and v_input:
                v_pairs = self.extract_addresses_from_input(v_input)
            if a_pairs and v_pairs:
                return bool(a_pairs & v_pairs)
        return False

    def analyze_label_1(self, entry):
        a = self._d(entry, 'attacker_details')
        v = self._d(entry, 'victim_details')
        p = self._d(entry, 'profits_details')

        a_hash, v_hash, p_hash = a.get('hash'), v.get('hash'), p.get('hash')
        a_transfers = a.get('token_transfers', []) or []
        v_transfers = v.get('token_transfers', []) or []
        p_transfers = p.get('token_transfers', []) or []

        a_block = None if a.get('blockNumber') is None else self._num(a.get('blockNumber'))
        v_block = None if v.get('blockNumber') is None else self._num(v.get('blockNumber'))
        p_block = None if p.get('blockNumber') is None else self._num(p.get('blockNumber'))
        a_idx = self._num(a.get('transactionIndex'), -1)
        v_idx = self._num(v.get('transactionIndex'), -1)
        p_idx = self._num(p.get('transactionIndex'), -1)

        heuristics = {
            'three_transaction_sequence': bool(entry.get('attackTx') and entry.get('victimTx') and entry.get('profitTx')),
            'same_attacker_address': self.check_same_attacker_address(a, p),
            'trading_pair_identity': self.check_trading_pair_identity(a_transfers, v_transfers, p_transfers),
            'distinct_transaction_hashes': bool(a_hash and v_hash and p_hash and a_hash != v_hash and v_hash != p_hash and a_hash != p_hash),
            'transaction_ordering': self.check_transaction_ordering(a_block, a_idx, v_block, v_idx, p_block, p_idx),
            'spatial_proximity_6_6': self.check_spatial_proximity_6_6(a_block, a_idx, v_block, v_idx, p_block, p_idx),
            'gas_price_gradient': self._insertion_gas_gradient(a, v, p),
            'token_amount_similarity': self.calculate_token_amount_similarity(a_transfers, p_transfers),
            'trading_pair_subset': self.check_trading_pair_subset(a_transfers, v_transfers, a.get('input', ''), v.get('input', '')),
        }
        # REVERSED EARLIER DECISION: 'trading_pair_identity' was previously
        # removed as "vanishingly rare, negligible signal" (0.03% at full
        # scale). Direct confirmation against the actual paper text shows
        # this IS Heuristic 3 verbatim ("The token contract addresses of
        # EA1, EV, and EA2 must be identical", c_A1 = c_V = c_A2) -- a
        # REQUIRED, paper-defined core heuristic, not an optional or
        # supplementary one. Its low empirical frequency is itself a
        # meaningful finding to report (most insertion attacks in this
        # dataset may route through intermediate hops rather than a single
        # shared token contract across all three legs), not a reason to
        # exclude it from measurement. Reinstated.
        return {
            'native_gates': {},  # Backward-compatible, permanently empty key
            'overlay_heuristics': heuristics,
        }

    def _insertion_gas_gradient(self, a, v, p):
        """
        Gas gradient for the 3-leg insertion sandwich: attacker pays >= victim,
        profit leg pays <= victim (closing leg typically at or below the
        victim's gas tier). Attacker-vs-victim comparison changed from strict
        '>' to '>=' per the uniform gas-operator decision applied across all
        labels (see check_gas_price_higher docstring for rationale/deviation
        note vs. the original baseline detector, which used strict '>').
        """
        a_gas = self._num(a.get('gasPrice'))
        v_gas = self._num(v.get('gasPrice'))
        p_gas = self._num(p.get('gasPrice'))
        return bool(a_gas > 0 and v_gas > 0 and p_gas > 0 and a_gas >= v_gas and p_gas <= v_gas)

    # ========================================================================
    # LABEL 2 — SUPPRESSION (Family C, standalone). Ported from existing file.
    # ========================================================================

    def analyze_label_2(self, entry, all_entries=None):
        attacker_txs = entry.get('attacker_transactions', []) or []
        if not attacker_txs:
            heuristics = {
                'transaction_cluster_2plus': False,
                'high_gas_consumption': False,
                'high_gas_efficiency': False,
                'assert_failure': False,
                'temporal_persistence': False,
                'contract_clustering': False,
            }
            return {'native_gates': {}, 'overlay_heuristics': heuristics}

        heuristics = {'transaction_cluster_2plus': len(attacker_txs) > 1}

        high_gas_all = all(self._num(tx.get('gasUsed')) > 21000 for tx in attacker_txs)
        heuristics['high_gas_consumption'] = high_gas_all

        high_eff_all = True
        for tx in attacker_txs:
            used, limit = self._num(tx.get('gasUsed')), self._num(tx.get('gas'))
            if limit <= 0 or (used / limit) <= 0.99:
                high_eff_all = False
                break
        heuristics['high_gas_efficiency'] = high_eff_all

        heuristics['assert_failure'] = any(tx.get('status', 1) == 0 for tx in attacker_txs)
        heuristics['temporal_persistence'] = self._check_temporal_persistence(entry, all_entries)

        to_addrs = [tx.get('to', '') for tx in attacker_txs if tx.get('to')]
        if to_addrs and len(attacker_txs) > 1:
            most_common = Counter(to_addrs).most_common(1)[0]
            heuristics['contract_clustering'] = most_common[1] > 1
        else:
            heuristics['contract_clustering'] = False

        return {'native_gates': {}, 'overlay_heuristics': heuristics}

    def _check_temporal_persistence(self, entry, all_entries, block_range=3):
        if not all_entries:
            return False
        attacker_txs = entry.get('attacker_transactions', [])
        if not attacker_txs:
            return False
        current_block_raw = attacker_txs[0].get('blockNumber')
        if current_block_raw is None:
            return False
        current_block = self._num(current_block_raw)
        neighbor_blocks = range(current_block - block_range, current_block + block_range + 1)
        neighbors = [e for e in all_entries
                     if e.get('attacker_transactions')
                     and e['attacker_transactions'][0].get('blockNumber') is not None
                     and self._num(e['attacker_transactions'][0].get('blockNumber')) in neighbor_blocks
                     and e is not entry]
        if not neighbors:
            return False
        current_contract = attacker_txs[0].get('to', '')
        current_size = len(attacker_txs)
        if not current_contract:
            return False
        for nb in neighbors:
            nb_txs = nb.get('attacker_transactions', [])
            if not nb_txs:
                continue
            nb_contract = nb_txs[0].get('to', '')
            nb_size = len(nb_txs)
            if nb_contract and nb_contract.lower() == current_contract.lower() and abs(nb_size - current_size) <= 2:
                return True
        return False

    # ========================================================================
    # LABEL 5 — REACTIVE OVERBID (Family D, standalone, inverted ordering)
    # Core R1-R7 per phase3_only_auction_detector.py, read from `extra`
    # where the detector precomputed bid_value_eth / noun_id, recomputed
    # where the increment-match logic needs contract-specific pct.
    # ========================================================================

    NOUNS_PROXY = "0x830bd73e4184cef73443c15111a1df14e495c706"
    NOUNS_INCREMENT_PCT = 2
    LIL_NOUNS_INCREMENT_PCT = 5
    OVERBID_TOLERANCE_WEI = 1_000

    def analyze_label_5(self, entry):
        a = self._d(entry, 'attacker_details')
        v = self._d(entry, 'victim_details')
        a_extra = a.get('extra', {}) or {}
        v_extra = v.get('extra', {}) or {}

        heuristics = {
            'different_senders': self.check_different_senders(a, v),
            'attacker_after_victim': self.check_attacker_after_victim(a, v),  # R2, INV
            'same_noun_id': (a_extra.get('noun_id') == v_extra.get('noun_id')) if (a_extra.get('noun_id') is not None and v_extra.get('noun_id') is not None) else None,  # R6/R3
            'attacker_tx_succeeded': (a.get('status') == 1),  # R5
        }
        # NOTE: 'gas_price_higher' removed entirely (not just set to None) --
        # label 5 has no baseline-7 overlay membership (not Family A), and
        # gas is a Support-tier-only signal (RS1) in the real detector, never
        # a core check. Carrying a permanent None placeholder cell added
        # clutter without conveying real information; removed per review.
        # NOTE: 'victim_bid_nonzero' (R7) removed per design decision — its
        # information is already implicitly enforced by minimum_increment_match
        # below: that computation guards on `v_val_wei > 0` and returns None
        # otherwise, so a zero victim bid can never produce a True match.
        # Keeping both would double-count the same underlying condition.

        # R4 — minimum increment match (KEY SIGNAL)
        #
        # BUGFIX: previously compared bid_value_eth as floats, which introduced
        # sub-wei rounding noise (confirmed via diagnostic_report — 4/442 entries
        # showed deviations of ~3.5e-07 ETH, i.e. effectively zero, causing false
        # mismatches). The original detector (phase3_only_auction_detector.py)
        # computes this in exact integer wei via `_is_minimum_increment()`:
        #   minimum = v_val + (v_val * pct // 100)   [integer floor division]
        # Reproduced here in integer wei terms using the raw `value` field
        # (wei) rather than the precomputed float `bid_value_eth`, eliminating
        # float precision loss entirely. Cross-label string/int coercion for
        # `value` (and other numeric fields) is handled by `_num`.
        auction_contract = self._n(a.get('to', ''))
        a_val_wei = self._num(a.get('value'))
        v_val_wei = self._num(v.get('value'))
        if v_val_wei > 0:
            pct = self.NOUNS_INCREMENT_PCT if auction_contract == self.NOUNS_PROXY else self.LIL_NOUNS_INCREMENT_PCT
            minimum_wei = v_val_wei + (v_val_wei * pct // 100)
            deviation_wei = abs(a_val_wei - minimum_wei)
            heuristics['minimum_increment_match'] = deviation_wei <= self.OVERBID_TOLERANCE_WEI
        else:
            heuristics['minimum_increment_match'] = None

        return {
            'native_gates': {},  # Backward-compatible, permanently empty key
            'overlay_heuristics': heuristics,
        }

    # ========================================================================
    # LABEL 7 — its source-verified detector checks are the complete scored
    # heuristic set; informational classification metadata is excluded.
    # ========================================================================

    def analyze_label_7(self, entry):
        gates = self._native_gates_label_7(entry)
        overlay = {
            k: v for k, v in gates.items()
            if k not in ('H7_hf_classification',)
        }
        return {
            'native_gates': {},
            'overlay_heuristics': overlay,
        }

    # ========================================================================
    # PUBLIC DISPATCH
    # ========================================================================

    _DISPATCH = {
        0: 'analyze_label_0',
        1: 'analyze_label_1',
        2: 'analyze_label_2',
        3: 'analyze_label_3',
        4: 'analyze_label_4',
        5: 'analyze_label_5',
        6: 'analyze_label_6',
        7: 'analyze_label_7',
    }

    def analyze(self, entry, label=None, all_entries=None):
        """
        Single entry point. `label` defaults to entry['label'] if not given.
        Returns: {'native_gates': {}, 'overlay_heuristics': {...}}

        `native_gates` is retained as an always-empty compatibility key.
        Every real detection heuristic is in `overlay_heuristics`, the
        single dict scored and analyzed by Phase 1/2/3. Values may be
        True, False, or None (N/A).

        DOMAIN GATE (labels 3/4/5/6/7 only): before computing any of that
        label's real heuristics, checks whether this entry's attacker/
        victim contract targets actually fall within that label's real
        domain (see _domain_gate_passed and the address constants above
        the class body for the exact sets and their detector-source
        provenance). If the gate fails, EVERY heuristic for this label is
        forced to None -- structurally not applicable -- rather than
        letting individual heuristics silently return a real True/False
        answer on an entry that was never a genuine candidate for this
        label in the first place. This is a Phase-4-driven fix: the
        original per-label detectors never needed this gate because every
        entry reaching the checker under a given label was already
        confirmed in-domain upstream; Phase 4 exposed the gap by scoring
        every entry against every label jointly.
        """
        if label is None:
            label = entry.get('label')
        method_name = self._DISPATCH.get(label)
        if method_name is None:
            raise ValueError(f"Unknown label: {label}")
        method = getattr(self, method_name)

        if label in (3, 4, 5, 6, 7) and not self._domain_gate_passed(entry, label):
            if label == 2:
                real_result = method(entry, all_entries=all_entries)
            else:
                real_result = method(entry)
            nulled_overlay = {k: None for k in real_result.get('overlay_heuristics', {})}
            return {'native_gates': {}, 'overlay_heuristics': nulled_overlay}

        if label == 2:
            return method(entry, all_entries=all_entries)
        return method(entry)