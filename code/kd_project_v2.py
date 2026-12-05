"""
White-box vs. black-box distillation at small scale, part 2 (follow-up experiments for the final report).

Students (all GPT-2 124M, same data; the teacher is MiniLLM/teacher-gpt2-1.5B, frozen):
  sft              hard-label baseline: cross-entropy on the human Dolly answers
  seqkd            black-box: cross-entropy on teacher-written answers (reused from run A: no regeneration)
  kd_fkl           white-box: 0.5 CE + 0.5 forward KL(teacher || student), teacher runs live
  kd_rkl           white-box: 0.5 CE + 0.5 reverse KL(student || teacher), teacher runs live
  kd_topk          white-box: forward KL over the teacher's top-20 only, teacher runs live (as run C)
  kd_fkl_pure      100% forward KL, no cross-entropy half
  kd_rkl_pure      100% reverse KL, no cross-entropy half
  kd_fkl_top20s    forward KL over a STORED top-20 file: the teacher is not loaded during training
  kd_rkl_top20s    reverse KL over the stored top-20; words outside the top-20 share the leftover probability
  topk_store       one-time teacher pass that writes the top-20 file (timed, like SeqKD's generation)
  teacher_entropy  entropy of the teacher's next-word distribution on the test answers

Every trained student also reports the entropy of its next-word distribution on the Dolly test answers
(teacher-forced): a direct measure of how spread out its probabilities are (forward KL = mode-covering).

Run presets (one Kaggle run each): see PRESETS below.
"""
import argparse, json, math, os, random, time, glob

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------- config
DEFAULTS = dict(
    student="gpt2", teacher="MiniLLM/teacher-gpt2-1.5B", tokenizer="gpt2",
    dolly_repo="MiniLLM/dolly", selfinst_repo="MiniLLM/self-inst",
    data_dir=None, out_dir="outputs",
    run="SMOKE2", seed=10, epochs=3,
    dev_num=1000, max_prompt_len=256, max_len=512,
    lr=5e-4, weight_decay=0.01, clip_grad=1.0,
    batch_size=32, micro_batch=8, micro_batch_kd=4,
    kd_ratio=0.5, topk=20,
    gen_max_new=256, gen_batch=32, teacher_gen_batch=24,
    val_n=300, sample_seeds="",            # "" = sampling seed equals the run seed
    entropy_n=500,                          # test answers used for the entropy measure
    train_limit=0, test_limit=0,
    seqkd_answers="",                       # path to seqkd_teacher_answers.jsonl (auto-searched under /kaggle/input)
    topk_path="",                           # path to a stored top-k file (built if missing)
    save_model=True, fp16=True,
)

JOBS_BY_RUN = {
    "D": ["teacher_entropy", "topk_store", "kd_fkl_top20s", "kd_rkl_top20s"],
    "E": ["kd_fkl_pure", "kd_rkl_pure"],
    "SEED": ["sft", "seqkd", "kd_fkl", "kd_rkl", "topk_store", "kd_fkl_top20s", "kd_rkl_top20s"],
    "L1": ["sft", "seqkd"], "L2": ["kd_fkl"], "L3": ["kd_rkl"],
    "SMOKE2": ["teacher_entropy", "seqkd", "kd_fkl_pure", "topk_store", "kd_fkl_top20s", "kd_rkl_top20s", "kd_topk"],
}
# preset name -> (job group, seed, epochs)
PRESETS = {"SMOKE2": ("SMOKE2", 10, 1), "D": ("D", 10, 3), "E": ("E", 10, 3),
           "S2": ("SEED", 20, 3), "S3": ("SEED", 30, 3),
           "L1": ("L1", 10, 20), "L2": ("L2", 10, 20), "L3": ("L3", 10, 20)}
SMOKE_OVERRIDES = dict(train_limit=64, test_limit=8, val_n=8, entropy_n=8, gen_max_new=24)

TEMPLATE_NO_INPUT = ("Below is an instruction that describes a task. "
                     "Write a response that appropriately completes the request.\n\n"
                     "### Instruction:\n{instruction}\n\n### Response:\n")
TEMPLATE_INPUT = ("Below is an instruction that describes a task, paired with an input that provides further context. "
                  "Write a response that appropriately completes the request.\n\n"
                  "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n")

# job -> (loss kind, KD weight, uses stored top-k)
KD_JOBS = {
    "kd_fkl": ("fkl", None, False), "kd_rkl": ("rkl", None, False), "kd_topk": ("fkl_topk", None, False),
    "kd_fkl_pure": ("fkl", 1.0, False), "kd_rkl_pure": ("rkl", 1.0, False),
    "kd_fkl_top20s": ("fkl_topk", None, True), "kd_rkl_top20s": ("rkl_topk", None, True),
}


def log(cfg, msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(cfg.out_dir, "log.txt"), "a") as f:
        f.write(line + "\n")


def set_seed(s):
    random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def with_retries(fn, what, tries=8, wait=30):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"[retry] {what}: {type(e).__name__}: {str(e)[:160]} -> waiting {wait * (i + 1)}s", flush=True)
            time.sleep(wait * (i + 1))


# ----------------------------------------------------------------------------- data
def fetch_repo(repo_id, cfg, name):
    if cfg.data_dir:
        return os.path.join(cfg.data_dir, name)
    from huggingface_hub import snapshot_download
    return with_retries(lambda: snapshot_download(repo_id, repo_type="dataset"), f"download {repo_id}")


def find_file(root, fname):
    hits = sorted(glob.glob(os.path.join(root, "**", fname), recursive=True), key=len)
    return hits[0] if hits else None


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def to_example(d):
    if "prompt" in d:
        prompt = d["prompt"].replace("<n>", "\n")
    else:
        inp = d.get("input", "") or ""
        prompt = (TEMPLATE_INPUT.format(instruction=d["instruction"], input=inp) if inp
                  else TEMPLATE_NO_INPUT.format(instruction=d["instruction"]))
    out = d.get("output", "")
    refs = out if isinstance(out, list) else [out]
    return {"prompt": prompt, "response": refs[0], "refs": refs}


def load_data(cfg):
    droot = fetch_repo(cfg.dolly_repo, cfg, "dolly")
    sroot = fetch_repo(cfg.selfinst_repo, cfg, "self-inst")
    raw_p, test_p, si_p = find_file(droot, "raw.jsonl"), find_file(droot, "valid.jsonl"), find_file(sroot, "valid.jsonl")
    if not (raw_p and test_p and si_p):
        raise FileNotFoundError(f"data files missing under {droot} / {sroot}")
    raw = [to_example(d) for d in read_jsonl(raw_p)]
    data = {"dev": raw[:cfg.dev_num], "train": raw[cfg.dev_num:],
            "dolly_test": [to_example(d) for d in read_jsonl(test_p)],
            "selfinst": [to_example(d) for d in read_jsonl(si_p)]}
    if cfg.train_limit:
        data["train"] = data["train"][:cfg.train_limit]
        data["dev"] = data["dev"][:max(cfg.val_n, 1)]
    if cfg.test_limit:
        data["dolly_test"] = data["dolly_test"][:cfg.test_limit]
        data["selfinst"] = data["selfinst"][:cfg.test_limit]
    return data


def tokenize_pairs(examples, tok, cfg):
    """MiniLLM-style: drop prompts > max_prompt_len, append EOS, truncate to max_len. Returns (ids, prompt_len)."""
    out = []
    for ex in examples:
        p = tok.encode(ex["prompt"], add_special_tokens=False)
        if len(p) > cfg.max_prompt_len:
            continue
        full = tok.encode(ex["prompt"] + ex["response"], add_special_tokens=False) + [tok.eos_token_id]
        full = full[:cfg.max_len]
        if len(full) <= len(p):
            continue
        out.append((full, len(p)))
    return out


def batches(items, micro, seed, epoch):
    rng = random.Random(seed * 1000 + epoch)
    idx = list(range(len(items))); rng.shuffle(idx)
    chunk = micro * 50
    groups = []
    for i in range(0, len(idx), chunk):
        c = sorted(idx[i:i + chunk], key=lambda j: len(items[j][0]))
        groups += [c[k:k + micro] for k in range(0, len(c), micro)]
    rng.shuffle(groups)
    return groups


def collate(items, pad_id, device):
    L = max(len(x[0]) for x in items)
    ids = torch.full((len(items), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(items), L), dtype=torch.long)
    lab = torch.full((len(items), L), -100, dtype=torch.long)
    for i, (full, plen) in enumerate(items):
        n = len(full)
        ids[i, :n] = torch.tensor(full); att[i, :n] = 1
        lab[i, plen:n] = ids[i, plen:n]
    return ids.to(device), att.to(device), lab.to(device)


# ----------------------------------------------------------------------------- models
def load_tok(cfg):
    from transformers import AutoTokenizer
    tok = with_retries(lambda: AutoTokenizer.from_pretrained(cfg.tokenizer), f"tokenizer {cfg.tokenizer}")
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_model(name, dtype, device):
    import transformers
    from transformers import AutoModelForCausalLM
    dkw = {"dtype": dtype} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": dtype}

    def _load():
        try:
            return AutoModelForCausalLM.from_pretrained(name, low_cpu_mem_usage=True, **dkw)
        except Exception as e:
            if "429" in str(e) or "Too Many Requests" in str(e) or "timed out" in str(e).lower():
                raise
            print(f"[load] {name}: {type(e).__name__}: {str(e)[:200]} -> retrying with safetensors revision refs/pr/1")
            return AutoModelForCausalLM.from_pretrained(name, low_cpu_mem_usage=True, revision="refs/pr/1",
                                                        use_safetensors=True, **dkw)
    m = with_retries(_load, f"model {name}")
    m.config.pad_token_id = m.config.eos_token_id
    return m.to(device)


def load_teacher(cfg, device):
    t = load_model(cfg.teacher, torch.float16 if device.type == "cuda" else torch.float32, device).eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


# ----------------------------------------------------------------------------- generation, ROUGE-L, entropy
_scorer = None


def rouge_l(pred, refs):
    global _scorer
    if _scorer is None:
        from rouge_score import rouge_scorer
        _scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return max(_scorer.score(prediction=pred, target=r)["rougeL"].fmeasure for r in refs)


@torch.no_grad()
def generate(model, tok, prompts, cfg, batch, do_sample=False, seed=0):
    model.eval()
    device = next(model.parameters()).device
    enc = [tok.encode(p, add_special_tokens=False)[-cfg.max_prompt_len:] for p in prompts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    outs = [None] * len(enc)
    if do_sample:
        set_seed(seed)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, L - len(enc[i]):] = torch.tensor(enc[i]); att[r, L - len(enc[i]):] = 1
        max_new = max(1, min(cfg.gen_max_new, cfg.max_len - L))
        with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.fp16 and device.type == "cuda"):
            g = model.generate(input_ids=ids.to(device), attention_mask=att.to(device), max_new_tokens=max_new, use_cache=True,
                               do_sample=do_sample, temperature=1.0 if do_sample else None,
                               top_k=0 if do_sample else None, top_p=1.0 if do_sample else None,
                               pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for r, i in enumerate(idx):
            outs[i] = tok.decode(g[r, L:], skip_special_tokens=True).strip()
    return outs


@torch.no_grad()
def entropy_eval(model, tok, examples, cfg, micro=8):
    """Mean entropy (nats) of the model's next-word distribution over the reference answer tokens (teacher-forced).
    Higher = probability spread over more words. Also returns mean probability of the top word."""
    model.eval()
    device = next(model.parameters()).device
    items = tokenize_pairs(examples[:cfg.entropy_n], tok, cfg)
    ent_sum, top_sum, n = 0.0, 0.0, 0
    for s in range(0, len(items), micro):
        ids, att, lab = collate(items[s:s + micro], tok.pad_token_id, device)
        mask = lab[:, 1:] != -100
        with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.fp16 and device.type == "cuda"):
            logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1][mask]
        logp = F.log_softmax(logits.float(), dim=-1)
        ent_sum += float(-(logp.exp() * logp).sum(-1).sum())
        top_sum += float(logp.max(-1).values.exp().sum())
        n += int(mask.sum())
    return {"entropy_nats": round(ent_sum / max(n, 1), 4), "top1_prob": round(top_sum / max(n, 1), 4), "tokens": n}


def evaluate(model, tok, sets, cfg, name, batch):
    res = {}
    seeds = [int(s) for s in str(cfg.sample_seeds).split(",") if s.strip()] or [cfg.seed]
    for set_name, exs in sets.items():
        prompts, refs = [e["prompt"] for e in exs], [e["refs"] for e in exs]
        sync(); t0 = time.time()
        greedy = generate(model, tok, prompts, cfg, batch)
        sync(); t_greedy = time.time() - t0
        rl_g = 100 * sum(rouge_l(p, r) for p, r in zip(greedy, refs)) / len(refs)
        rl_s, samples = [], None
        for sd in seeds:
            samp = generate(model, tok, prompts, cfg, batch, do_sample=True, seed=sd)
            samples = samples or samp
            rl_s.append(100 * sum(rouge_l(p, r) for p, r in zip(samp, refs)) / len(refs))
        res[set_name] = {"rougeL_greedy": round(rl_g, 2), "rougeL_sampled": round(sum(rl_s) / len(rl_s), 2),
                         "rougeL_sampled_per_seed": [round(x, 2) for x in rl_s], "n": len(refs),
                         "greedy_gen_seconds": round(t_greedy, 1)}
        with open(os.path.join(cfg.out_dir, f"preds_{name}_{set_name}.jsonl"), "w") as f:
            for e, p, q in zip(exs, greedy, samples):
                f.write(json.dumps({"prompt": e["prompt"], "ref": e["refs"][0], "greedy": p, "sampled": q}) + "\n")
        log(cfg, f"[eval] {name} {set_name}: greedy R-L {rl_g:.2f}, sampled R-L {res[set_name]['rougeL_sampled']}")
    res["entropy_dolly_test"] = entropy_eval(model, tok, sets["dolly_test"], cfg)
    log(cfg, f"[eval] {name} entropy on Dolly test answers: {res['entropy_dolly_test']}")
    return res


# ----------------------------------------------------------------------------- stored top-k
@torch.no_grad()
def build_topk_store(teacher, items, tok, cfg, device, path):
    """One teacher pass over the training answers; keeps, for every answer token, the teacher's top-k
    log-probabilities (full-softmax values), their token ids, and the log of the leftover probability mass."""
    k = cfg.topk
    vals, idxs, tails, offsets, pos = [], [], [], [0], 0
    micro = cfg.micro_batch_kd
    for s in range(0, len(items), micro):
        chunk = items[s:s + micro]
        ids, att, lab = collate(chunk, tok.pad_token_id, device)
        mask = lab[:, 1:] != -100
        with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.fp16 and device.type == "cuda"):
            logits = teacher(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1][mask]
        logp = F.log_softmax(logits.float(), dim=-1)
        v, ix = logp.topk(k, dim=-1)
        tail = torch.log1p(-v.exp().sum(-1).clamp(max=1 - 1e-6))
        vals.append(v.half().cpu()); idxs.append(ix.int().cpu()); tails.append(tail.float().cpu())
        for (full, plen) in chunk:              # per-example token counts, in item order
            pos += len(full) - plen
            offsets.append(pos)
    store = {"vals": torch.cat(vals), "idx": torch.cat(idxs), "tail": torch.cat(tails),
             "offsets": torch.tensor(offsets, dtype=torch.long), "k": k, "n_items": len(items)}
    assert store["vals"].shape[0] == pos, (store["vals"].shape, pos)
    torch.save(store, path)
    return store


def store_slice(store, item_ids, device):
    off = store["offsets"]
    parts = [slice(int(off[j]), int(off[j + 1])) for j in item_ids]
    v = torch.cat([store["vals"][p] for p in parts]).to(device).float()
    ix = torch.cat([store["idx"][p] for p in parts]).to(device).long()
    tail = torch.cat([store["tail"][p] for p in parts]).to(device)
    return v, ix, tail


# ----------------------------------------------------------------------------- losses
def kd_term(kind, s_logits, t_logits=None, k=20, stored=None):
    """Mean per-token divergence at answer positions. s_logits: [N, V]."""
    logq = F.log_softmax(s_logits.float(), dim=-1)
    if kind == "fkl":
        logp = F.log_softmax(t_logits.float(), dim=-1)
        return (logp.exp() * (logp - logq)).sum(-1).mean()
    if kind == "rkl":
        logp = F.log_softmax(t_logits.float(), dim=-1)
        return (logq.exp() * (logq - logp)).sum(-1).mean()
    if stored is not None:
        vals, idx, tail = stored                         # vals: full-softmax log-probs of the teacher's top-k
    else:
        vals, idx = F.log_softmax(t_logits.float(), dim=-1).topk(k, dim=-1)
        tail = torch.log1p(-vals.exp().sum(-1).clamp(max=1 - 1e-6))
    if kind == "fkl_topk":                               # forward KL renormalised over the top-k (as in run C)
        logp_k = F.log_softmax(vals, dim=-1)
        return (logp_k.exp() * (logp_k - logq.gather(-1, idx))).sum(-1).mean()
    if kind == "rkl_topk":                               # reverse KL; words outside the top-k share the leftover mass
        V = logq.shape[-1]
        logp = (tail - math.log(V - k)).unsqueeze(-1).expand_as(logq).clone()
        logp.scatter_(-1, idx, vals)
        return (logq.exp() * (logq - logp)).sum(-1).mean()
    raise ValueError(kind)


# ----------------------------------------------------------------------------- training
def train_student(job, train_items, tok, cfg, device, dev_set, teacher=None, park=None, store=None):
    if park is not None and device.type == "cuda":
        park.to("cpu"); torch.cuda.empty_cache()
    try:
        return _train_student(job, train_items, tok, cfg, device, dev_set, teacher, store)
    finally:
        if park is not None and device.type == "cuda":
            park.to(device)


def _train_student(job, train_items, tok, cfg, device, dev_set, teacher=None, store=None):
    set_seed(cfg.seed)
    student = load_model(cfg.student, torch.float32, device)
    student.config.use_cache = False
    kind, ratio, use_store = KD_JOBS.get(job, (None, None, False))
    is_kd = kind is not None
    ratio = cfg.kd_ratio if ratio is None else ratio
    micro = cfg.micro_batch_kd if (is_kd and not use_store) else cfg.micro_batch
    accum = max(1, cfg.batch_size // micro)
    steps_per_epoch = math.ceil(len(train_items) / (micro * accum))
    total = steps_per_epoch * cfg.epochs
    opt = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    use_amp = cfg.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if device.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    train_seconds, tokens, best, history = 0.0, 0, (-1.0, None, -1), []
    log(cfg, f"[train] {job}: {len(train_items)} examples, micro {micro} x accum {accum}, {total} steps, "
             f"loss {'CE' if not is_kd else f'{1 - ratio:.1f} CE + {ratio:.1f} {kind}'}{' (stored top-k)' if use_store else ''}")
    for ep in range(cfg.epochs):
        student.train()
        groups = batches(train_items, micro, cfg.seed, ep)
        sync(); t0 = time.time()
        opt.zero_grad(set_to_none=True)
        run_lm, run_kd, n_mb = 0.0, 0.0, 0
        for gi, g in enumerate(groups):
            ids, att, lab = collate([train_items[j] for j in g], tok.pad_token_id, device)
            tgt = lab[:, 1:]
            mask = tgt != -100
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                s_all = student(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1]
            s_logits = s_all[mask]
            lm = F.cross_entropy(s_logits.float(), tgt[mask])
            loss = lm
            if is_kd:
                if use_store:
                    kd = kd_term(kind, s_logits, k=cfg.topk, stored=store_slice(store, g, device))
                else:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        t_logits = teacher(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1][mask]
                    kd = kd_term(kind, s_logits, t_logits, k=cfg.topk)
                loss = (1 - ratio) * lm + ratio * kd
                run_kd += kd.item()
            run_lm += lm.item(); n_mb += 1
            tokens += int(att.sum())
            scaler.scale(loss / accum).backward()
            if (gi + 1) % accum == 0 or gi + 1 == len(groups):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.clip_grad)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
            if (gi + 1) % (accum * 50) == 0:
                log(cfg, f"  {job} ep{ep + 1} step {(gi + 1) // accum}/{steps_per_epoch} lm {run_lm / n_mb:.3f}"
                         + (f" kd {run_kd / n_mb:.4f}" if is_kd else ""))
        sync(); ep_time = time.time() - t0
        train_seconds += ep_time
        val = generate(student, tok, [e["prompt"] for e in dev_set], cfg, cfg.gen_batch)
        val_rl = 100 * sum(rouge_l(p, e["refs"]) for p, e in zip(val, dev_set)) / len(dev_set)
        history.append({"epoch": ep + 1, "train_seconds": round(ep_time, 1), "lm_loss": round(run_lm / n_mb, 4),
                        "kd_loss": round(run_kd / n_mb, 5) if is_kd else None, "val_rougeL_greedy": round(val_rl, 2)})
        log(cfg, f"[train] {job} epoch {ep + 1}: {ep_time / 60:.1f} min, val R-L {val_rl:.2f}")
        if val_rl > best[0]:
            best = (val_rl, {k_: v.detach().to("cpu", copy=True) for k_, v in student.state_dict().items()}, ep + 1)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    student.load_state_dict(best[1])
    cost = {"train_seconds": round(train_seconds, 1), "train_minutes": round(train_seconds / 60, 2),
            "peak_gpu_mem_gb": round(peak, 2) if peak else None, "tokens_seen": tokens,
            "tokens_per_second": round(tokens / max(train_seconds, 1e-9), 1), "micro_batch": micro,
            "grad_accum": accum, "epochs": cfg.epochs, "best_epoch": best[2], "best_val_rougeL": round(best[0], 2),
            "kd_ratio": ratio if is_kd else None, "teacher_on_gpu": bool(is_kd and not use_store),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    if cfg.save_model:
        mdir = os.path.join(cfg.out_dir, "models", job)
        student.half().save_pretrained(mdir); student.float()
    return student, cost, history


# ----------------------------------------------------------------------------- main
def find_seqkd_answers(cfg):
    if cfg.seqkd_answers and os.path.exists(cfg.seqkd_answers):
        return cfg.seqkd_answers
    for root in ("/kaggle/input", cfg.out_dir, "."):
        hits = sorted(glob.glob(os.path.join(root, "**", "seqkd_teacher_answers.jsonl"), recursive=True))
        if hits:
            return hits[0]
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        else:
            ap.add_argument(f"--{k}", type=type(v) if v is not None else str, default=v)
    ap.add_argument("--preset", default="")
    cfg = ap.parse_args(argv)
    label = cfg.preset or cfg.run
    if cfg.preset:
        cfg.run, cfg.seed, cfg.epochs = PRESETS[cfg.preset]
    if cfg.run.upper() == "SMOKE2":
        for k, v in SMOKE_OVERRIDES.items():
            setattr(cfg, k, v)
    cfg.out_dir = os.path.join(cfg.out_dir, label)
    os.makedirs(cfg.out_dir, exist_ok=True)
    jobs = JOBS_BY_RUN.get(cfg.run.upper(), [j.strip() for j in cfg.run.split(",")])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(cfg, f"preset {label}: jobs {jobs}, seed {cfg.seed}, epochs {cfg.epochs}, on {device}"
             + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    tok = load_tok(cfg)
    data = load_data(cfg)
    dev_set = data["dev"][:cfg.val_n]
    test_sets = {"dolly_test": data["dolly_test"], "selfinst": data["selfinst"]}
    gold_items = tokenize_pairs(data["train"], tok, cfg)
    log(cfg, f"data: train {len(data['train'])} ({len(gold_items)} kept), dev {len(dev_set)}, "
             f"dolly_test {len(data['dolly_test'])}, selfinst {len(data['selfinst'])}")

    results = {"config": vars(cfg), "jobs": {}}
    res_path = os.path.join(cfg.out_dir, f"results_{label}.json")

    def save():
        with open(res_path, "w") as f:
            json.dump(results, f, indent=2)
    save()

    needs_live_teacher = any(j in ("teacher_entropy", "topk_store") or (j in KD_JOBS and not KD_JOBS[j][2]) for j in jobs)
    teacher = load_teacher(cfg, device) if needs_live_teacher else None
    if teacher is not None and device.type == "cuda":
        results["teacher_weights_gpu_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    store = None
    store_path = cfg.topk_path or os.path.join(cfg.out_dir, f"top{cfg.topk}_store.pt")

    for job in jobs:
        log(cfg, f"========== {job} ==========")
        entry = {}
        if job == "teacher_entropy":
            entry["entropy_dolly_test"] = entropy_eval(teacher, tok, data["dolly_test"], cfg)
            log(cfg, f"[eval] teacher entropy: {entry['entropy_dolly_test']}")
        elif job == "topk_store":
            if device.type == "cuda":
                teacher.to(device); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            sync(); t0 = time.time()
            store = build_topk_store(teacher, gold_items, tok, cfg, device, store_path)
            sync(); secs = time.time() - t0
            entry["store"] = {"seconds": round(secs, 1), "minutes": round(secs / 60, 2), "tokens": int(store["vals"].shape[0]),
                              "file_mb": round(os.path.getsize(store_path) / 2**20, 1),
                              "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None,
                              "mean_top_k_mass": round(float((1 - store["tail"].exp()).mean()), 4)}
            log(cfg, f"[store] top-{cfg.topk} for {entry['store']['tokens']} tokens in {secs / 60:.1f} min, "
                     f"{entry['store']['file_mb']} MB, teacher mass in top-{cfg.topk}: {entry['store']['mean_top_k_mass']}")
        elif job == "sft":
            st, cost, hist = train_student(job, gold_items, tok, cfg, device, dev_set, park=teacher)
            entry.update(cost=cost, history=hist, eval=evaluate(st, tok, test_sets, cfg, job, cfg.gen_batch)); del st
        elif job == "seqkd":
            path = find_seqkd_answers(cfg)
            if not path:
                raise FileNotFoundError("seqkd_teacher_answers.jsonl not found: add run A's file as a Kaggle input "
                                        "(see the notebook instructions) so the teacher does not regenerate for ~2 hours")
            gen = read_jsonl(path)
            gen_seconds = gen[0].get("_gen_seconds_total")
            if cfg.train_limit:
                gen = gen[:cfg.train_limit]
            log(cfg, f"[seqkd] reusing {len(gen)} teacher answers from {path} (original generation {gen_seconds}s)")
            pseudo = [{"prompt": g["prompt"], "response": g["response"]} for g in gen if g["response"].strip()]
            items = tokenize_pairs(pseudo, tok, cfg)
            st, cost, hist = train_student(job, items, tok, cfg, device, dev_set, park=teacher)
            cost["teacher_generation_seconds"] = gen_seconds
            cost["total_seconds_incl_generation"] = round((gen_seconds or 0) + cost["train_seconds"], 1)
            entry.update(cost=cost, history=hist, eval=evaluate(st, tok, test_sets, cfg, job, cfg.gen_batch)); del st
        elif job in KD_JOBS:
            use_store = KD_JOBS[job][2]
            if use_store:
                if store is None:
                    if not os.path.exists(store_path):
                        raise FileNotFoundError(f"{store_path} missing: run topk_store first in this preset")
                    store = torch.load(store_path)
                assert store["n_items"] == len(gold_items), "stored top-k does not match the training items"
                if teacher is not None and device.type == "cuda":   # train truly without the teacher on the GPU
                    teacher.to("cpu"); torch.cuda.empty_cache()
                st, cost, hist = train_student(job, gold_items, tok, cfg, device, dev_set, store=store)
            else:
                if device.type == "cuda" and teacher is not None:
                    teacher.to(device)
                st, cost, hist = train_student(job, gold_items, tok, cfg, device, dev_set, teacher=teacher)
            entry.update(cost=cost, history=hist, eval=evaluate(st, tok, test_sets, cfg, job, cfg.gen_batch)); del st
        else:
            raise ValueError(f"unknown job {job}")
        results["jobs"][job] = entry
        save()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        log(cfg, f"[saved] {res_path}")
    log(cfg, "done.")
    return results


if __name__ == "__main__":
    main()
