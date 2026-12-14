"""Heuristic definitions: evaluates the detection heuristics of all 8 attack labels.

  Label 0: Displacement            (Family A, baseline)
  Label 1: Insertion               (Family B, standalone)
  Label 2: Suppression             (Family C, standalone)
  Label 3: NFT Mint Sniping        (Family A)
  Label 4: NFT Buy Displacement    (Family A)
  Label 5: NFT Auction Reactive Overbid (Family D, standalone, inverted ordering)
  Label 6: Liquidation Oracle Displacement (standalone, no victim tx)
  Label 7: Liquidation Atomic Sandwich     (Family E, standalone, single-tx)

DESIGN CONVENTIONS:

1. TRI-STATE RETURN: every heuristic function returns True, False, or None. None means "structurally inapplicable to
   this label / this entry", NOT the same as False. Downstream (Phase 1 frequency analysis, Phase 2 weight
   optimization, Phase 3 mutual information) None is excluded and the rest renormalized, never treated as 0.

2. SINGLE SCORED HEURISTIC SET: every label's detection heuristics are returned in "overlay_heuristics" and used by all
   three phases. "native_gates" is always empty and kept only for the shape of the return value.

3. SUPPORTING/INFORMATIONAL SIGNALS are read from `extra` for reference only and are NEVER included in the scored
   output dict. Examples: baseline RS1-RS5 / wash-trade flags; label-6 H6 bonus deviation and H7
   competing-liquidator presence; label-7 H5 round-trip buyback and H6 repayment-route signal, label-6 H2
   classification/subtype, and label-7 health-factor classification.

4. Field access is defensive throughout (entries may have partial/missing data)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

from collections import Counter


class UnifiedHeuristicChecker:

    # ========================================================================
    # DOMAIN GATES: pre-heuristic contract/protocol membership checks
    # ========================================================================
    # Several per-label heuristics (both_target_nft_contract, H1_successful_liquidation,
    # H2_position_liquidatable_prior when extra fields are absent) could return True/False on entries that have
    # nothing to do with that label's domain, e.g. two DEX-router transactions satisfying "attacker.to ==
    # victim.to", or any successful transaction satisfying "attacker tx status == 1". This matters when every
    # entry is scored against EVERY label jointly.
    #
    # Each label therefore has one explicit domain-membership gate, checked BEFORE its heuristics are computed. If
    # an entry fails the gate, ALL of that label's heuristics return None (not applicable), never False.
    #
    # The addresses below are those of the mining detectors (mining/), so each label's set matches the domain in
    # which its detector looks for candidates.

    # Label 3 (Mint Sniping): direct NFT collection/minter contracts only, as mint sniping never routes through
    # a marketplace (NFT_COLLECTIONS + ArtBlocks minters of the mint-sniping detector).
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
        # Legacy ArtBlocks minters used as tx.to in the labelled set
        "0x0e8bd86663e3c2418900178e96e14c51b2859957",  # ArtBlocks legacy minter (purchase)
        "0xaa6ebab3bf3ce561305bd53e4bd3b3945920b176",  # ArtBlocks legacy minter (purchase)
        "0x32710950b014c2d29ea24f480dd02c7e4610663b",  # ArtBlocks-path minter in labeled set
        "0xd219f61bb5a3ffdecb4362610977f1dab3930ee2",  # ArtBlocks-path minter in labeled set
    }

    # Label 4 (Buy Displacement): NFT_MARKETPLACES only, as the victim must route through a marketplace (the
    # constant is defined further below).

    # Label 5 (Auction Reactive Overbid): Nouns / Lil Nouns auction proxies only.
    AUCTION_PROXIES = {
        "0x830bd73e4184cef73443c15111a1df14e495c706",  # Nouns Auction House proxy
        "0x55e0f7a3bb39a28bd7bcc458e04b3cf00ad3219e",  # Lil Nouns Auction proxy
    }

    # Labels 6/7 (Liquidation Oracle Displacement, Atomic Sandwich): lending-protocol contracts. Neither label has
    # an independent victim transaction (label 6 compares attacker and oracle; label 7 is a single atomic tx).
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
        """Returns True if this entry is structurally in-domain for `label`, False otherwise. Callers must map a False
        result to None for EVERY heuristic of that label: a domain mismatch means "not applicable", not "checked and
        failed".

        Labels 3/4/5 are gated on `.to` (mint contract / marketplace / auction proxy), as in their detectors.

        Labels 6/7 are gated on the structure of the payload, not on attacker.to, because the liquidation is often called
        through a proxy or bot contract and the detectors do not read that field:

          Label 6: oracle-displacement detector fields on attacker_details.extra (h2_subtype / h2_classification /
            h3_self_liquidation / h4_gas_above_median) AND an oracle_details.hash. Gas-only EIP-1559 metadata in
            `extra` is NOT enough.
          Label 7: the atomic-sandwich `extra.heuristics` payload is present."""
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
        """Coerce a possibly string-typed numeric field (value, gasPrice, gasUsed, gas, transactionIndex, blockNumber,
        etc.) to int.

        Some labels store such fields as decimal strings (e.g. "1000000000000000000"), others as int. As every entry is
        scored against every label's checker, the coercion is applied at every numeric field read.

        Returns `default` if the value cannot be coerced (None, empty string or malformed value)."""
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
        """Extract ABI-encoded addresses from calldata. Each ABI parameter word is 32 bytes (64 hex chars); a
        right-aligned address occupies the last 20 bytes (40 hex chars) after 12 zero bytes (24 hex chars) of padding.

        The scan starts after the 4-byte function selector and advances by full 32-byte words, matching the ABI encoding."""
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
        """Candidate pre-filter of Torres et al. (displacement detector): interleaved 4-byte n-grams with an offset of 1 BYTE
        (2 hex chars), where at least 95% of the n-grams of a transaction input must match those of an earlier input.

        This is a DIFFERENT measurement from plain substring containment (check_input_containment): interleaved n-grams also
        detect a copy whose bytes are NOT one contiguous substring of the attacker's input, e.g. if the attacker's wrapper
        contract inserts bytes in the MIDDLE of the copied payload.

        Returns the fraction of the SHORTER transaction's n-grams that occur anywhere in the LONGER transaction's n-gram
        set, independent of the order (the set-membership semantics of the paper's Bloom filter)."""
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
        """Length-ratio check of Torres et al. (Heuristic 3), following their displacement detector: once the later input is
        contained in the earlier one (`input in memoized_input`), the proportion is the number of 4-byte chunks of the later
        input divided by that of the earlier input, and it must exceed 0.25. Given containment, this is a simple LENGTH RATIO
        of the two inputs, not a separate similarity measure.

        It is distinct from the paper's 95% interleaved n-gram PRE-FILTER, which finds the candidate pairs (see
        calculate_ngram_overlap_95pct / check_ngram_match_95pct above).

        Returns the length ratio (a float in [0, 1] when containment holds, else 0.0). Callers must check
        check_input_containment() FIRST; see analyze_label_0."""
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
        """Direct field comparison first (a.to vs v.to), then fallback to token-transfer-derived addresses if either
        direct field is empty.

        The fallback compares both the token contract address (rawContract.address) and the transfer `to` field: a
        deliberately loose set, since either can represent where the value went, depending on the transfer shape."""
        a_to = self._n(a_details.get('to', ''))
        v_to = self._n(v_details.get('to', ''))
        if a_to and v_to:
            return a_to != v_to
        a_pairs = self._pairs_from_token_transfers(a_details)
        v_pairs = self._pairs_from_token_transfers(v_details)
        a_recv = {p[1] for p in a_pairs if p[1]}
        v_recv = {p[1] for p in v_pairs if p[1]}
        # ALSO include the token contract address itself (rawContract.address OR transfer.to)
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
        """Gas comparison operator: >= (not strict >), applied uniformly across all labels for consistency. This deviates
        from the original detectors of Torres et al. for labels 0 and 1, which use strict '>'. The detector of label 4 also
        uses '>=', with an additional effective-gas branch (coinbase bribe adjustment) that is not implemented here."""
        a_gas = self._num(a_details.get('gasPrice'))
        v_gas = self._num(v_details.get('gasPrice'))
        return a_gas > 0 and v_gas > 0 and a_gas >= v_gas

    # ========================================================================
    # FAMILY A: SHARED BASELINE-7 OVERLAY (labels 0, 3, 4)
    # Applied uniformly across the family. N/A per the mapping table. Label 6 is not part of the family: it has
    # no victim_details-based comparison (see analyze_label_6).
    # ========================================================================

    def _overlay_family_a(self, entry, label):
        """
        Returns the baseline-7 overlay dict for a Family A entry.
        `label` determines which cells are None (structurally inapplicable)
        per the finalized mapping table.
        """
        a = self._d(entry, 'attacker_details')
        v = self._d(entry, 'victim_details')

        # Defensive check for a Family A entry whose victim transaction is missing.
        v_is_empty = not v.get('hash')

        overlay = {}

        # different_senders: applicable to 0, 3, 4.
        if v_is_empty:
            overlay['different_senders'] = None
        else:
            overlay['different_senders'] = self.check_different_senders(a, v)

        # attacker_before_victim: applicable to 0, 3, 4.
        if v_is_empty:
            overlay['attacker_before_victim'] = None
        else:
            overlay['attacker_before_victim'] = self.check_attacker_before_victim(a, v)

        # gas_price_higher: applicable to 0, 3, 4.
        if v_is_empty:
            overlay['gas_price_higher'] = None
        else:
            overlay['gas_price_higher'] = self.check_gas_price_higher(a, v)

        # victim_transaction_failed: applicable to 0, 3, 4 when victim data exists.
        if v_is_empty:
            overlay['victim_transaction_failed'] = None
        else:
            v_status = v.get('status', 1)
            overlay['victim_transaction_failed'] = (v_status == 0)

        # input_containment_primary / input_similarity_25pct: N/A for label 3 (mint calldata is not "copied" the way a
        # buy order is) and for label 4: in marketplace calldata, attacker and victim differ in the buyer's own
        # embedded address, which breaks substring containment, and the 4-byte chunks do not align with the 32-byte ABI
        # words. The resulting 0% (0 of 2,371) reflects the calldata format, not the absence of copying.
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

        # different_receivers: applicable to LABEL 0 ONLY.
        #
        # For labels 3 and 4, different_receivers (a.to != v.to) is the exact logical negation of
        # both_target_nft_contract (a.to == v.to) in all labelled entries where both are applicable (1,005 label-3
        # and 2,371 label-4 entries). It would restate the same fact with inverted polarity, and a weight search
        # cannot detect that, so it returns None for these two labels. Label 0 is not defined by a shared
        # destination contract, so there it is an independent, scored heuristic.
        # is not defined by attacker/victim sharing a single destination
        # contract the way 3/4 are), so different_receivers remains a real,
        # independently meaningful, fully scored heuristic for label 0 only.
        if v_is_empty or label in (3, 4):
            overlay['different_receivers'] = None
        else:
            overlay['different_receivers'] = self.check_different_receivers(a, v)

        # both_target_nft_contract / victim_marketplace_membership: computed for BOTH labels 3 and 4, not only for
        # the label each was defined for, so that the two labels can be told apart: the victim.to of a label-3 entry
        # is not in NFT_MARKETPLACES, and a label-4 entry does not share a specific minter contract (False, not
        # None). None only when v_is_empty, or for label 0, where these NFT checks are not meaningful.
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
    # LABEL 6: DETECTION HEURISTICS, read from the `extra` fields computed by the detector.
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
        """True iff this entry carries the oracle-displacement detector payload.

        On the labelled data, 5,982/5,982 label-6 entries pass, and 0/1,515 mint (label 3) and 0/1,418 atomic-sandwich
        (label 7) entries."""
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

        # H1 and H2 are computed only for entries with a genuine liquidation context: H1 ("attacker tx status == 1")
        # holds for almost any successful transaction, and a missing h2_subtype would read as False instead of
        # unknown. A non-empty `extra` is not enough, because many entries carry EIP-1559 gas metadata there. The
        # oracle-displacement detector fields and oracle_details.hash are required (see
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
        # H1: successful liquidation (guaranteed by the event collection; verified here against the attacker tx status).
        a_details = self._d(entry, 'attacker_details')
        gates['H1_successful_liquidation'] = (a_details.get('status') == 1)

        # H2: position liquidatable prior / block-state classification.
        # h2_subtype distinguishes NETWORK_STATE (already liquidatable in a prior block) from BLOCK_STATE (became
        # liquidatable through the same-block oracle update). The position was liquidatable in BOTH cases, so the check
        # is the presence of either subtype; h2_classification describes something else (whether the case is a
        # front-running instance) and is not used. A missing h2_subtype gives None ("unknown"), not False.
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

        # H5: oracle asset relevance. The attached AnswerUpdated event must be for the liquidated collateral/debt asset,
        # not merely the nearest oracle update of any kind. Stored on oracle_details.extra by the alignment step
        # (mining/liq_align.py), so it is True for every confirmed aligned entry by construction.
        oracle_extra = oracle.get('extra', {}) or {}
        asset_match = oracle_extra.get('oracle_asset_matches_liquidation')
        gates['H5_oracle_asset_matches_liquidation'] = (
            asset_match if isinstance(asset_match, bool) else None
        )

        # oracle_before_liquidator: the oracle transaction precedes the attacker's liquidation transaction, in the same
        # block or in an earlier one. In the labelled data, oracle_delta_blocks is between 1 and 5 for every entry. The
        # signed value precomputed by the detector is used directly.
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
    # LABEL 7: DETECTION HEURISTICS, read from `extra` as computed by the atomic-sandwich detector.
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
        """Mint Sniping: the core checks of the detector (mining/nft_mint_sniping.py, verify_mint_pair()):
          1. different_senders        : attacker.from != victim.from
          2. both_target_nft_contract : attacker.to == victim.to (direct field comparison, NOT a token_transfers
             overlap, which would be N/A whenever the victim tx failed and emitted no transfer logs)
          3. victim_failed_mint       : victim.status == 0
          4. attacker_before_victim   : cross-block (victim_block > attacker_block) OR same-block with
             victim.transactionIndex > attacker.transactionIndex
          5. gas_ordering_confirmed   : attacker_gas >= victim_gas (both > 0)"""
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
        """Buy Displacement: the core checks of the detector (mining/nft_buy_displacement.py, verify_attacker_tx()):
          1. different_senders            : attacker.from != victim.from
          2. attacker_before_victim       : cross-block by construction, or same-block with attacker.transactionIndex <
             victim.transactionIndex
          3. victim_marketplace_membership: victim.to in NFT_MARKETPLACES
          4. gas_ordering_confirmed       : attacker_gas >= victim_gas (both > 0). The detector also accepts an
             effective-gas-with-Flashbots-bribe check that needs the block's coinbase/miner data; only the nominal-gas
             half is reproduced here.
          5. victim_failed                : victim.status == 0

        Limitation: the detector treats gas ordering as N/A for cross-block pairs (the attacker already succeeded in an
        earlier block). This check does not distinguish cross-block from same-block pairs, as attacker_block/victim_block
        are not consistently available here, so it may report False rather than N/A for a cross-block detection."""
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
    # LABEL 1: INSERTION (Family B, standalone). No baseline-7 overlay applies (not a Family A member).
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
        """Torres et al. H2: the number of tokens bought by EA1 must be similar to the number of tokens sold by EA2, with a
        difference of at most 1%.

        Torres defines a transfer event as E = (s, r, a, c, h, i, g): ONE sender, ONE receiver, ONE amount `a`, ONE token
        contract `c`. H2 compares a SPECIFIC transfer event of EA1 with a SPECIFIC transfer event of EA2 for the SAME token
        contract, not the sums over all transfers of a transaction (which would mix in router hops and fee transfers).

        For each token contract present in both EA1 and EA2, every (EA1 event, EA2 event) pair sharing that contract is
        checked. Returns True if ANY such pair has amounts within 1% of each other, else False."""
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
        # 'trading_pair_identity' is Heuristic 3 of Torres et al.: the token contracts of EA1, EV and EA2 must be
        # identical. It holds for only 0.03% of the labelled insertion attacks, possibly because most route through
        # intermediate hops rather than one token contract shared by all three legs.
        return {
            'native_gates': {},  # Backward-compatible, permanently empty key
            'overlay_heuristics': heuristics,
        }

    def _insertion_gas_gradient(self, a, v, p):
        """Gas gradient for the 3-leg insertion sandwich: attacker pays >= victim, profit leg pays <= victim (closing leg
        typically at or below the victim's gas tier). Attacker vs victim uses '>=' as for all labels (see
        check_gas_price_higher)."""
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
    # LABEL 5: REACTIVE OVERBID (Family D, standalone, inverted ordering)
    # Core checks R1-R7 of the detector (mining/nft_auction_overbid.py). Read from `extra` where the detector stored
    # bid_value_eth / noun_id; recomputed where the increment check needs the contract-specific percentage.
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
        # 'gas_price_higher' is not part of label 5: gas is only a supporting signal (RS1) in the detector, not a core
        # check. 'victim_bid_nonzero' (R7) is not listed either, because minimum_increment_match below already guards on
        # `v_val_wei > 0`; keeping both would double-count the same condition.

        # R4: minimum increment match (KEY SIGNAL). Computed in exact integer wei, as in the detector:
        #   minimum = v_val + (v_val * pct // 100)   [integer floor division]
        # from the raw `value` field, because the float `bid_value_eth` has sub-wei rounding noise that causes false
        # mismatches. `_num` handles string/int coercion.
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
    # LABEL 7: the detector checks are the complete scored heuristic set; informational metadata is excluded.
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
        """Single entry point. `label` defaults to entry['label'] if not given.
        Returns: {'native_gates': {}, 'overlay_heuristics': {...}}

        `native_gates` is always empty. Every detection heuristic is in `overlay_heuristics`, the single dict scored and
        analyzed by Phases 1-3. Values may be True, False, or None (N/A).

        DOMAIN GATE (labels 3/4/5/6/7 only): before computing a label's heuristics, checks whether this entry falls within
        that label's domain (see _domain_gate_passed and the address constants above). If the gate fails, EVERY heuristic
        of this label is None (not applicable), because all entries are scored against all labels jointly."""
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