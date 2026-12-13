"""fastpath.py (2026-10-05) -- VERIFIED fast verdict for the reference system (label-stop semantics).

Reference: classify_windows_batch([w], **REF_KW, stop_after_label=True) = full-prompt prefill + greedy decode until
the label value is complete. Fast path computes the SAME greedy tokens with less work:
  1. the 6 fixed prompt prefixes (instruction + routed tier-2 RAG context, text before '--- WINDOW:') are prefilled
     ONCE and their KV cache reused (cropped back after every window);
  2. one forward over [window suffix + drafted output tokens] (draft = the benign answer '{\\n  "label": "benign",'),
     then at most a few incremental greedy steps if the model departs from the draft (attack labels).
Certification: every emitted token must be the argmax with (top1 - top2) >= delta, where delta exceeds twice the
largest logit drift ever measured between fast and reference path (calibrate.py). Then the reference argmax is the
same token, so the reference produces the same tokens and the same label. Anything else -> None (caller falls back
to the exact reference path)."""
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()
import os, re, torch
_TIMING = os.environ.get('FAST_TIMING') == '1'

LABEL_DONE = re.compile(r'"label"\s*:\s*"?([0-9]+|benign)[^0-9A-Za-z]')
LABEL_RE = re.compile(r'"label"\s*:\s*"?([0-9]|benign)')
MARKER = "--- WINDOW:"
DRAFT_TEXT = '{\n  "label": "benign",'
# answer shapes seen in reference outputs (val10 fallbacks); used ONLY to draft tokens -- every token is verified
TEMPLATES = ('{\n  "label": "benign",', '{\n\n  "label": "benign",',
             'Based on the transactions provided, I have analyzed the window and determined that the label is:\n\n"benign"'
             '\n\nHere is the JSON object with the transaction roles:\n\n{\n  "label": "benign",')
NUM_END = re.compile(r'"label"\s*:\s*"?([0-9]+)$')       # lever 4: number token just emitted (Llama-3 keeps <=3 digits in one token)
PROSE_LABEL = re.compile(r'(?:label is|label for this window (?:is|to be)|predict the label[^.:\n]{0,40}?(?:is|to be))\s*:?\s*\**\s*"?(benign|[0-9]+)"?(?=[^0-9A-Za-z])', re.I)
SPEC_TEMPLATES = (   # recurring answer openings (from recorded outputs); drafts only, every token is checked vs argmax
    'Based on the transactions provided, I have analyzed the window and determined that the label is:\n\n',
    'Based on the transactions provided, I predict the label for this window to be ',
    'Here is the JSON object that summarizes the analysis:\n\n{\n  "label":',
    'Here is the JSON object:\n\n{\n  "label":',
    '{\n\n  "label":',
)
PROSE_DIGIT = re.compile(r'the label is:\s*"?([0-9])"?$')
PROSE_JSON_TAIL = '\n\nHere is the JSON object with the transaction roles:\n\n{{\n  "label": {},'


class FastVerdict:
    def __init__(self, ct, model, tok, ref_kw, delta, max_steps=6, max_seq_length=17920, int8=False, templates=False, compile=False,
                 early_digit=False, prose_label=False, spec_templates=False, fast_argmax=False, lcp_reuse=False,
                 quote_rule=False, max_prefixes=0):
        self.fast_argmax, self.lcp_reuse = fast_argmax, lcp_reuse          # option-2 levers 5 and 6 (opt-in)
        self.last_suffix = {}                                               # prefix text -> suffix kept in its cache
        self.spec_templates = spec_templates                              # option-2 prose drafting (opt-in)
        self.early_digit, self.prose_label = early_digit, prose_label    # option-2 levers 4 and 3 (opt-in)
        self.templates = templates                           # opt-in: template drafting + prose handled in the tree
        # opt-in: fast-path forwards go through torch.compile (Triton fused kernels); the exact path keeps the eager model
        self.fm = torch.compile(model, dynamic=True) if compile else model
        self.ct, self.model, self.tok, self.kw = ct, model, tok, ref_kw
        self.delta, self.max_steps, self.msl = delta, max_steps, max_seq_length
        self.draft = tok(DRAFT_TEXT, add_special_tokens=False)["input_ids"]
        # lever 7 (opt-in): draft '{\n  "label": ' ending in the SPACE token; at that position the model's choice is
        # ' "' (quoted -> always 'benign' in 11k recorded outputs) or ' ' (bare -> a digit, read from the next row)
        self.quote_rule = quote_rule
        if quote_rule:
            d2 = tok('{\n  "label": "benign"', add_special_tokens=False)["input_ids"]
            self.quote_tok = d2[5]                                   # ' "'
            self.draft = d2[:5] + tok('{\n  "label": 7', add_special_tokens=False)["input_ids"][5:6]   # ... '":', ' '
        self.comma = tok(",", add_special_tokens=False)["input_ids"][0]
        import copy
        self.tok_prep = copy.deepcopy(tok)                   # own instance for the prefetch thread (not thread-safe)
        import collections
        self.prefix = collections.OrderedDict()              # prefix text -> (ids list, DynamicCache), LRU order
        self.max_prefixes = int(max_prefixes or 0)           # >0 = keep at most this many prefix caches (LRU)
        self.stats = {"fast": 0, "fallback": {}}
        self.int8 = int8                                     # INT8 linears ON only inside fast-path forwards
        import int8_fast
        self._mode = (lambda: int8_fast.enabled(True)) if int8 else (lambda: int8_fast.enabled(False))

    def templated(self, w):
        from prompt_builder import build_context_routed
        kw = self.kw
        p = self.ct._build_prompt_for_window(
            w, live_mode=kw["live_mode"], request_self_flag=False,
            rag_context_block=build_context_routed(w, kw["routed_context_tier"], store=None) or None,
            rag_tier=kw["routed_context_tier"], splice_at_window_marker=True,
            lessons_block=None, lessons_placement=kw["lessons_placement"])
        return self.ct._apply_chat_template(self._tk(), p)

    def full_ids(self, t):                                   # exactly the reference tokenizer call
        return self._tk()([t], return_tensors="pt", padding=True, truncation=True, max_length=self.msl)["input_ids"][0].tolist()

    def _tmpl_ids(self, T):
        c = self.__dict__.setdefault("_tmpl_cache", {})
        if T not in c:
            c[T] = self.tok(T, add_special_tokens=False)["input_ids"]
        return c[T]

    def _tk(self):
        import threading
        return self.tok if threading.current_thread() is threading.main_thread() else self.tok_prep

    def _prefix(self, ptext):
        if ptext not in self.prefix:
            ids = self.tok([ptext], truncation=True, max_length=self.msl)["input_ids"][0]
            with torch.no_grad(), self._mode():
                out = self.fm(input_ids=torch.tensor([ids], device=self.model.device), use_cache=True, logits_to_keep=1)
            self.prefix[ptext] = (list(ids), out.past_key_values)
            while self.max_prefixes and len(self.prefix) > self.max_prefixes:   # evict least recently used
                old, _ = self.prefix.popitem(last=False)
                self.last_suffix.pop(old, None)
                self.stats["evicted"] = self.stats.get("evicted", 0) + 1
        elif self.max_prefixes:
            self.prefix.move_to_end(ptext)
        return self.prefix[ptext]

    def verdict_batch(self, items):
        """opt-in, --batch N: ONE forward over [suffix + draft] of several windows that share a prefix.
        items = [(prompt text, token ids), ...]. Rows are LEFT-padded so the draft positions line up; each row gets its
        own position ids (prefix length onward) and an attention mask that hides the padding, on a temporary copy of
        the prefix KV cache (the shared cache is not touched). A row is decided here only when its argmax tokens give
        the label inside the draft (the finish() rule of lever 8); every other row -> None, and the caller runs the
        unchanged single-window path on it. Labels can still differ from batch 1 through GEMM-shape numerics: that is
        what the batch 2/4/8 label-identity test measures."""
        if len(items) < 2:
            return [None] * len(items)
        from transformers import DynamicCache
        t0 = items[0][0]; k = t0.find(MARKER)
        if k < 0:
            return [None] * len(items)
        ptext = t0[:k]
        pids, cache = self._prefix(ptext); L = len(pids)
        rows = []
        for t, ids in items:
            if t[:t.find(MARKER)] != ptext or ids[:L] != pids or len(ids) <= L:
                return [None] * len(items)
            rows.append(list(ids[L:]) + list(self.draft))
        n, W = len(rows), max(len(r) for r in rows)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        dev = self.model.device
        inp = torch.tensor([[pad] * (W - len(r)) + r for r in rows], device=dev)
        att = torch.tensor([[1] * L + [0] * (W - len(r)) + [1] * len(r) for r in rows], device=dev)
        pos = torch.tensor([[L] * (W - len(r)) + list(range(L, L + len(r))) for r in rows], device=dev)
        out = [None] * n
        with torch.no_grad(), self._mode():
            tmp = DynamicCache(config=self.model.config)
            for li, layer in enumerate(cache.layers):
                tmp.update(layer.keys[:, :, :L].expand(n, -1, -1, -1).contiguous(),
                           layer.values[:, :, :L].expand(n, -1, -1, -1).contiguous(), li)
            o = self.fm(input_ids=inp, attention_mask=att, position_ids=pos, past_key_values=tmp, use_cache=True,
                        logits_to_keep=len(self.draft) + 1)
            AM = o.logits.argmax(-1).tolist()                # [n][len(draft)+1]
            del tmp, o
        for r, am in enumerate(AM):
            o_ = []
            for j, a in enumerate(am):
                if self.quote_rule and j == len(self.draft) - 1 and a == self.quote_tok and o_ == self.draft[:j]:
                    out[r] = {"label": "benign", "text": self.tok.decode(o_ + [a]), "tokens": o_ + [a]}; break
                o_.append(a)
                txt = self.tok.decode(o_, skip_special_tokens=True)
                lab = self._done(txt)
                if lab:
                    out[r] = {"label": lab, "text": txt, "tokens": o_}; break
                if j < len(self.draft) and a == self.draft[j]:
                    continue
                break
        self.stats["batch_rows"] = self.stats.get("batch_rows", 0) + n
        self.stats["batch_decided"] = self.stats.get("batch_decided", 0) + sum(x is not None for x in out)
        self.stats["fast"] += sum(x is not None for x in out)
        return out

    def _fail(self, why):
        self.stats["fallback"][why] = self.stats["fallback"].get(why, 0) + 1
        return None

    @staticmethod
    def _top2(logits):
        v, i = torch.topk(logits.float(), 2)
        return int(i[0]), float(v[0] - v[1])

    def _spec_guess(self, out):
        """draft continuation: rest of a known answer opening whose tokens extend `out` (prose / '{\\n\\n' openings)."""
        for T in SPEC_TEMPLATES:
            ids = self._tmpl_ids(T)
            if len(ids) > len(out) and ids[:len(out)] == out:
                return ids[len(out):]
        return []

    def _done(self, txt):
        """label value if the answer has reached it, else None."""
        m = LABEL_DONE.search(txt)
        if m:
            return m.group(1)
        if self.early_digit:
            m = NUM_END.search(txt)
            if m:
                return m.group(1)
        if self.prose_label and not txt.lstrip().startswith("{"):
            m = PROSE_LABEL.search(txt)
            if m:
                return m.group(1).lower()
        return None

    def verdict(self, w, return_logits=False, prepared=None, between=None):
        """-> {"label", "tokens", "min_margin", "steps"} certified, or None (use the reference path)."""
        t, ids = prepared if prepared is not None else (self.templated(w), None)
        k = t.find(MARKER)
        if k < 0:
            return self._fail("no_marker")
        pids, cache = self._prefix(t[:k])
        ids = ids if ids is not None else self.full_ids(t)
        L = len(pids)
        if ids[:L] != pids or len(ids) <= L:
            return self._fail("prefix_token_boundary")
        suffix = ids[L:]
        dev = self.model.device
        out_tokens, margins, logit_rows = [], [], []
        quote_benign = False
        fwd_done = False; ptext = t[:k]
        if _TIMING:
            torch.cuda.synchronize(); self._t_start = __import__('time').perf_counter(); self.t_main = 0.0
        try:
            with torch.no_grad(), self._mode():
                m0 = 0
                if self.lcp_reuse:                            # lever 6: reuse the previous window's shared opening
                    prev = self.last_suffix.pop(ptext, None)
                    if prev and cache.get_seq_length() != L + len(prev):
                        prev = None                               # cache not in the expected state -> no reuse
                    if prev:
                        lim = min(len(prev), len(suffix) - 1)
                        while m0 < lim and prev[m0] == suffix[m0]:
                            m0 += 1
                    cache.crop(L + m0)
                x = suffix[m0:] + self.draft
                o = self.fm(input_ids=torch.tensor([x], device=dev), past_key_values=cache, use_cache=True,
                               logits_to_keep=len(self.draft) + 1)
                fwd_done = True; self.last_reused = m0
                if _TIMING:                                   # opt-in probe (env FAST_TIMING=1): main-forward time
                    torch.cuda.synchronize(); self.t_main = __import__('time').perf_counter() - self._t_start
                lg = o.logits[0]                              # row j predicts output token j
                if self.fast_argmax and self.delta == 0 and not return_logits:
                    am_g = lg.argmax(-1)
                    if between is not None:                   # lever 9: CPU work for the NEXT window runs here,
                        between()                             # while this window's forward is still on the GPU
                    am = am_g.tolist()
                else:
                    am = None
                pos = L + len(suffix)                         # cache position of output token 0
                j = 0
                quote_benign = False
                while True:
                    a, m = (am[j], 99.0) if am is not None else self._top2(lg[j])   # lever 5: one sync for all rows
                    if self.quote_rule and j == len(self.draft) - 1 and a == self.quote_tok and out_tokens == self.draft[:j]:
                        out_tokens.append(a); margins.append(m); quote_benign = True; break
                    if return_logits:
                        logit_rows.append(lg[j].float().cpu())
                    out_tokens.append(a); margins.append(m)
                    if m < self.delta:
                        v2, i2 = torch.topk(lg[j].float(), 3)
                        self.last_fail = {"pos": len(out_tokens) - 1, "so_far": self.tok.decode(out_tokens[:-1]),
                                          "top": [(self.tok.decode([int(x)]), round(float(v2[0] - y), 3)) for x, y in zip(i2, v2)]}
                        return self._fail("low_margin")
                    txt = self.tok.decode(out_tokens, skip_special_tokens=True)
                    if self._done(txt):
                        break
                    if j < len(self.draft) and a == self.draft[j]:
                        j += 1
                        continue
                    # departed from the draft (or draft exhausted): incremental greedy steps
                    cache.crop(pos + len(out_tokens) - 1)    # keep KV only for accepted tokens before `a`
                    Lc = pos + len(out_tokens) - 1               # cache length (excludes out_tokens[-1])
                    steps = 0
                    while True:
                        steps += 1
                        if steps > self.max_steps:
                            return self._fail("too_many_steps")
                        g = self._spec_guess(out_tokens) if (self.spec_templates and self.delta == 0) else []
                        if g:
                            # speculative step (option 2, greedy): feed last token + drafted continuation in ONE forward,
                            # keep drafted tokens only while they equal the model's own argmax
                            o = self.fm(input_ids=torch.tensor([[out_tokens[-1]] + g], device=dev), past_key_values=cache,
                                        use_cache=True, logits_to_keep=len(g) + 1)
                            rows = o.logits[0]; i = 0; fin = False
                            while True:
                                a = int(rows[i].argmax()); out_tokens.append(a); margins.append(99.0)
                                if self._done(self.tok.decode(out_tokens, skip_special_tokens=True)):
                                    fin = True; break
                                if i < len(g) and a == g[i]:
                                    i += 1; continue
                                break
                            if fin:
                                break
                            Lc = Lc + 1 + i; cache.crop(Lc)
                            continue
                        Lc += 1
                        o = self.fm(input_ids=torch.tensor([[out_tokens[-1]]], device=dev), past_key_values=cache,
                                       use_cache=True)
                        a, m = self._top2(o.logits[0, -1])
                        if return_logits:
                            logit_rows.append(o.logits[0, -1].float().cpu())
                        out_tokens.append(a); margins.append(m)
                        if m < self.delta:
                            v2, i2 = torch.topk(o.logits[0, -1].float(), 3)
                            self.last_fail = {"pos": len(out_tokens) - 1, "so_far": self.tok.decode(out_tokens[:-1]),
                                              "top": [(self.tok.decode([int(x)]), round(float(v2[0] - y), 3)) for x, y in zip(i2, v2)]}
                            return self._fail("low_margin")
                        if self._done(self.tok.decode(out_tokens, skip_special_tokens=True)):
                            break
                    break
        finally:
            if self.lcp_reuse and fwd_done:                   # keep this window's suffix for the next one
                cache.crop(L + len(suffix)); self.last_suffix[ptext] = list(suffix)
            else:
                cache.crop(L)                                 # restore the shared prefix cache
        txt = self.tok.decode(out_tokens, skip_special_tokens=True)
        lab = "benign" if quote_benign else self._done(txt)
        if not lab:
            return self._fail("no_label")
        self.stats["fast"] += 1
        r = {"label": lab, "tokens": out_tokens, "text": txt, "min_margin": min(margins)}
        if return_logits:
            r["logit_rows"] = logit_rows
        return r

    # ---------------------------------------------------------------------------------------------------------
    def prepare(self, w):
        """CPU part (prompt text + reference token ids); safe to run ahead in a thread."""
        t = self.templated(w)
        return t, self.full_ids(t)

    def verdict_tree(self, w, max_leaves=8, max_steps=None, prepared=None):
        return self._verdict_tree(w, max_leaves, max_steps or (40 if self.templates else 25), prepared)

    def _verdict_tree(self, w, max_leaves, max_steps, prepared):
        """Branch-certified verdict. Wherever the top token is not ahead by >= delta, EVERY token within delta of the
        top is a possible reference choice; all such branches are followed to a label. Returns
        {"leaves": [labels], "text": greedy-branch text, "steps": n} -- the reference label is guaranteed to be one of
        the leaves (under the calibrated drift bound) -- or None if the tree is too large (use the reference path)."""
        t, ids = prepared if prepared is not None else self.prepare(w)
        k = t.find(MARKER)
        if k < 0:
            return self._fail("no_marker")
        pids, cache = self._prefix(t[:k])
        L = len(pids)
        if ids[:L] != pids or len(ids) <= L:
            return self._fail("prefix_token_boundary")
        suffix = ids[L:]
        dev, d = self.model.device, self.delta
        leaves, texts, budget = [], [], {"steps": 0}

        class _TooBig(Exception):
            pass

        def cands(row):
            v, i = torch.topk(row.float(), 8)
            top = float(v[0])
            return [int(x) for x, y in zip(i, v) if top - float(y) < d or int(x) == int(i[0])]

        def leaf(toks):
            txt = self.tok.decode(toks, skip_special_tokens=True)
            if LABEL_DONE.search(txt):
                leaves.append(LABEL_DONE.search(txt).group(1)); texts.append(txt)
                if len(leaves) > max_leaves:
                    raise _TooBig("leaves")
                return True
            return False

        def guess(prefix, c):
            """speculative continuation after choosing c (only saves calls; every guessed token is verified)."""
            if self.templates:                              # template drafting: draft the rest of a known answer shape
                txt = self.tok.decode(prefix + [c], skip_special_tokens=True)
                m = PROSE_DIGIT.search(txt)                 # prose named a digit -> its JSON repeats it
                shapes = list(TEMPLATES) + ([txt + PROSE_JSON_TAIL.format(m.group(1))] if m else [])
                toks = prefix + [c]
                for T in shapes:                            # 1) token-level: template tokens extend our tokens
                    ids = self._tmpl_ids(T)
                    if len(ids) > len(toks) and ids[:len(toks)] == toks:
                        return ids[len(toks):]
                for T in shapes:                            # 2) text-level fallback
                    if T.startswith(txt) and len(T) > len(txt):
                        return self.tok(T[len(txt):], add_special_tokens=False)["input_ids"]
            n = len(prefix)
            if n < len(self.draft) and c != self.draft[n]:
                return self.draft[n + 1:]                     # e.g. '{\n\n' instead of '{\n' -> rest of the answer
            if self.tok.decode([c]).strip().isdigit():
                return [self.comma]
            return []

        def dfs(prefix, row, clen):
            for c in cands(row):
                toks = prefix + [c]
                if leaf(toks):
                    continue
                budget["steps"] += 1
                if budget["steps"] > max_steps:
                    raise _TooBig("steps")
                g = guess(prefix, c)
                cache.crop(clen)
                o = self.fm(input_ids=torch.tensor([[c] + g], device=dev), past_key_values=cache, use_cache=True,
                               logits_to_keep=len(g) + 1)
                rows = o.logits[0]
                i, done = 0, False
                while i < len(g) and cands(rows[i]) == [g[i]]:   # accept guessed tokens that are the certain choice
                    toks = toks + [g[i]]; i += 1
                    if leaf(toks):
                        done = True
                        break
                if not done:
                    dfs(toks, rows[i], clen + 1 + i)

        import time as _t
        self.last_timing = {"main_s": 0.0, "dfs_s": 0.0, "forwards": 0, "suffix_tokens": len(suffix)}
        try:
            with torch.no_grad(), self._mode():
                _t0 = _t.perf_counter()
                o = self.fm(input_ids=torch.tensor([suffix + self.draft], device=dev), past_key_values=cache,
                               use_cache=True, logits_to_keep=len(self.draft) + 1)
                torch.cuda.synchronize(); self.last_timing["main_s"] = _t.perf_counter() - _t0
                lg = o.logits[0]
                pos = L + len(suffix)
                if not self.templates and not self.tok.decode([int(lg[0].argmax())]).lstrip().startswith("{"):
                    raise _TooBig("prose")                      # prose opening: tree would explode -> exact path now
                j = 0
                while j < len(self.draft):                       # walk the draft while it is the certain choice
                    cs = cands(lg[j])
                    if cs != [self.draft[j]]:
                        break
                    j += 1
                    txt = self.tok.decode(self.draft[:j], skip_special_tokens=True)
                    if LABEL_DONE.search(txt):
                        leaves.append(LABEL_DONE.search(txt).group(1)); texts.append(txt)
                        break
                if not leaves:
                    _t1 = _t.perf_counter()
                    dfs(self.draft[:j], lg[j], pos + j)
                    torch.cuda.synchronize(); self.last_timing["dfs_s"] = _t.perf_counter() - _t1
                self.last_timing["forwards"] = budget["steps"]
        except _TooBig as e:
            return self._fail("tree_" + str(e))
        finally:
            cache.crop(L)
        self.stats["fast"] += 1
        return {"leaves": leaves, "text": texts[0], "steps": budget["steps"]}

    # ------------------------------------------------------------------------------------------------------------
    # lever 8 (option 2, opt-in): double-buffered fast path. launch() enqueues a window's main forward and returns at
    # once (argmax rows copied to pinned host memory, CUDA event recorded); finish() reads them later. The GPU loop
    # launches window i+1 BEFORE finishing window i, so the GPU never waits for CPU bookkeeping. Same computations as
    # verdict() (incl. lever 6/7); windows needing more steps (prose, '{\n\n', ...) are redone on a scratch prefix copy.
    def launch(self, ptext, ids):
        pids, cache = self._prefix(ptext)
        L = len(pids)
        if ids[:L] != pids or len(ids) <= L:
            return None
        suffix = ids[L:]
        with torch.no_grad(), self._mode():
            m0 = 0
            if self.lcp_reuse:
                prev = self.last_suffix.pop(ptext, None)
                if prev and cache.get_seq_length() in (L + len(prev), L + len(prev) + len(self.draft)):
                    cache.crop(L + len(prev))
                    lim = min(len(prev), len(suffix) - 1)
                    while m0 < lim and prev[m0] == suffix[m0]:
                        m0 += 1
            cache.crop(L + m0)
            o = self.fm(input_ids=torch.tensor([suffix[m0:] + self.draft], device=self.model.device),
                        past_key_values=cache, use_cache=True, logits_to_keep=len(self.draft) + 1)
            am = o.logits[0].argmax(-1)
            pool = self.__dict__.setdefault('_pin_pool', [])        # reuse pinned buffers (pinned alloc is slow)
            if len(pool) < 4 or pool[0].shape != am.shape:
                pool[:] = [torch.empty(am.shape, dtype=am.dtype, pin_memory=True) for _ in range(4)]
                self._pin_i = 0
            host = pool[self._pin_i % 4]; self._pin_i += 1
            host.copy_(am, non_blocking=True)
            ev = torch.cuda.Event(); ev.record()
        if self.lcp_reuse:
            self.last_suffix[ptext] = list(suffix)           # cache now holds prefix + suffix + draft
        return {"ptext": ptext, "ids": ids, "host": host, "ev": ev}

    def finish(self, h):
        h["ev"].synchronize()
        self.n_redo = getattr(self, 'n_redo', 0)
        am = h["host"].tolist()
        out = []
        for j, a in enumerate(am):
            if self.quote_rule and j == len(self.draft) - 1 and a == self.quote_tok and out == self.draft[:j]:
                self.stats["fast"] += 1
                return {"label": "benign", "text": self.tok.decode(out + [a]), "tokens": out + [a]}
            out.append(a)
            txt = self.tok.decode(out, skip_special_tokens=True)
            lab = self._done(txt)
            if lab:
                self.stats["fast"] += 1
                return {"label": lab, "text": txt, "tokens": out}
            if j < len(self.draft) and a == self.draft[j]:
                continue
            break
        self.n_redo += 1
        return self._redo(h["ptext"], h["ids"])            # needs incremental steps -> isolated redo

    def _redo(self, ptext, ids):
        from transformers import DynamicCache
        pids, cache = self._prefix(ptext); L = len(pids)
        tmp = DynamicCache(config=self.model.config)
        for li, layer in enumerate(cache.layers):
            tmp.update(layer.keys[:, :, :L].clone(), layer.values[:, :, :L].clone(), li)
        saved, lcp = self.prefix[ptext], self.lcp_reuse
        self.prefix[ptext] = (pids, tmp); self.lcp_reuse = False
        try:
            return self.verdict(None, prepared=(ptext + MARKER, ids))
        finally:
            self.prefix[ptext] = saved; self.lcp_reuse = lcp
