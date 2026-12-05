"""
White-box vs. black-box distillation at small scale (reimplementation of MiniLLM's baselines).

Students (all GPT-2 120M, same data, same budget):
  sft      hard-label baseline: cross-entropy on the human Dolly answers
  seqkd    black-box: cross-entropy on answers sampled from the teacher
  kd_fkl   white-box: 0.5 * CE + 0.5 * forward KL(teacher || student) per token  (MiniLLM's "KD" baseline)
  kd_rkl   white-box: 0.5 * CE + 0.5 * reverse KL(student || teacher) per token  (token-level version of MiniLLM's idea)
  kd_topk  ablation: forward KL using only the teacher's top-k probabilities

Teacher: MiniLLM/teacher-gpt2-1.5B (the paper's own fine-tuned teacher).
Data:    MiniLLM/dolly (train/valid from raw.jsonl, first 1000 = valid; test = valid.jsonl, 500)
         MiniLLM/self-inst (252) as the out-of-distribution test set.

Every training job logs wall-clock training time, peak GPU memory and tokens/second.
Run groups (one Kaggle run each):  A = teacher eval + sft + seqkd,  B = kd_fkl + kd_rkl,  C = kd_topk
"""
import argparse, json, math, os, random, time, glob

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------- config
DEFAULTS = dict(
    student="gpt2",                              # GPT-2 120M (HF id; 124M params)
    teacher="MiniLLM/teacher-gpt2-1.5B",
    tokenizer="gpt2",
    dolly_repo="MiniLLM/dolly",
    selfinst_repo="MiniLLM/self-inst",
    data_dir=None,                               # local folder with dolly/ and self-inst/ (skips download)
    out_dir="outputs",
    run="A",                                     # A | B | C | or comma list of jobs, e.g. "sft,kd_fkl"
    seed=10,                                     # MiniLLM's seed
    dev_num=1000, max_prompt_len=256, max_len=512,
    epochs=3,                                    # MiniLLM used 20; reduced for budget
    lr=5e-4, weight_decay=0.01, clip_grad=1.0,
    batch_size=32,                               # effective batch (MiniLLM: 2 x 16 GPUs)
    micro_batch=8, micro_batch_kd=4,
    kd_ratio=0.5, topk=20,
    gen_max_new=256,                             # cap on generated tokens (eval + SeqKD data)
    gen_batch=32, teacher_gen_batch=24,
    val_n=300,                                   # dev prompts used to pick the best epoch (greedy ROUGE-L)
    sample_seeds="10",                           # paper protocol: sample at T=1, average over these seeds
    train_limit=0, test_limit=0,                 # >0 = use only that many examples (debugging)
    fp16=True,
)

JOBS_BY_RUN = {"A": ["teacher_eval", "sft", "seqkd"], "B": ["kd_fkl", "kd_rkl"], "C": ["kd_topk"],
               "SMOKE": ["teacher_eval", "sft", "seqkd", "kd_fkl", "kd_rkl", "kd_topk"]}
SMOKE_OVERRIDES = dict(train_limit=64, test_limit=8, val_n=8, epochs=1, gen_max_new=24)

TEMPLATE_NO_INPUT = ("Below is an instruction that describes a task. "
                     "Write a response that appropriately completes the request.\n\n"
                     "### Instruction:\n{instruction}\n\n### Response:\n")
TEMPLATE_INPUT = ("Below is an instruction that describes a task, paired with an input that provides further context. "
                  "Write a response that appropriately completes the request.\n\n"
                  "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n")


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


# ----------------------------------------------------------------------------- data
def with_retries(fn, what, tries=8, wait=30):
    """Hugging Face sometimes answers 429 / 5xx when busy: wait and try again instead of crashing the run."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"[retry] {what}: {type(e).__name__}: {str(e)[:160]} -> waiting {wait * (i + 1)}s ({i + 1}/{tries - 1})", flush=True)
            time.sleep(wait * (i + 1))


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
    """Normalise a MiniLLM record to {prompt, response, refs}."""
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
        raise FileNotFoundError(f"Expected raw.jsonl + valid.jsonl in {droot} and valid.jsonl in {sroot}. "
                                f"Found: {sorted(glob.glob(os.path.join(droot, '**'), recursive=True))[:20]} "
                                f"{sorted(glob.glob(os.path.join(sroot, '**'), recursive=True))[:20]}")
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
    """MiniLLM-style: drop prompts > max_prompt_len, append EOS, truncate to max_len."""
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
    """Shuffle, then sort inside chunks by length so padding stays small."""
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
        lab[i, plen:n] = ids[i, plen:n]          # response tokens + EOS only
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
        except Exception as e:  # the teacher ships .bin weights; newer transformers may refuse them on older torch
            if "429" in str(e) or "Too Many Requests" in str(e) or "timed out" in str(e).lower():
                raise
            print(f"[load] {name}: {type(e).__name__}: {str(e)[:200]} -> retrying with safetensors revision refs/pr/1")
            return AutoModelForCausalLM.from_pretrained(name, low_cpu_mem_usage=True, revision="refs/pr/1",
                                                        use_safetensors=True, **dkw)
    m = with_retries(_load, f"model {name}")
    m.config.pad_token_id = m.config.eos_token_id
    return m.to(device)


# ----------------------------------------------------------------------------- generation + ROUGE-L
_scorer = None


def rouge_l(pred, refs):
    global _scorer
    if _scorer is None:
        from rouge_score import rouge_scorer
        _scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)   # same scorer as MiniLLM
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


def evaluate(model, tok, sets, cfg, name, batch):
    """Greedy ROUGE-L (deterministic) + sampled ROUGE-L at T=1 averaged over seeds (MiniLLM protocol)."""
    res = {}
    seeds = [int(s) for s in str(cfg.sample_seeds).split(",") if s.strip()]
    for set_name, exs in sets.items():
        prompts, refs = [e["prompt"] for e in exs], [e["refs"] for e in exs]
        sync(); t0 = time.time()
        greedy = generate(model, tok, prompts, cfg, batch)
        sync(); t_greedy = time.time() - t0
        rl_g = 100 * sum(rouge_l(p, r) for p, r in zip(greedy, refs)) / len(refs)
        rl_s = []
        for sd in seeds:
            samp = generate(model, tok, prompts, cfg, batch, do_sample=True, seed=sd)
            rl_s.append(100 * sum(rouge_l(p, r) for p, r in zip(samp, refs)) / len(refs))
        res[set_name] = {"rougeL_greedy": round(rl_g, 2),
                         "rougeL_sampled": round(sum(rl_s) / len(rl_s), 2) if rl_s else None,
                         "rougeL_sampled_per_seed": [round(x, 2) for x in rl_s],
                         "n": len(refs), "greedy_gen_seconds": round(t_greedy, 1)}
        with open(os.path.join(cfg.out_dir, f"preds_{name}_{set_name}.jsonl"), "w") as f:
            for e, p in zip(exs, greedy):
                f.write(json.dumps({"prompt": e["prompt"], "ref": e["refs"][0], "greedy": p}) + "\n")
        log(cfg, f"[eval] {name} {set_name}: greedy R-L {rl_g:.2f}, sampled R-L {res[set_name]['rougeL_sampled']}")
    return res


# ----------------------------------------------------------------------------- losses
def kd_term(kind, s_logits, t_logits, k):
    """s_logits, t_logits: [N, V] logits at response positions only. Returns mean per-token divergence."""
    logq = F.log_softmax(s_logits.float(), dim=-1)
    if kind == "kd_fkl":                                  # KL(p || q): mode-covering (standard KD)
        logp = F.log_softmax(t_logits.float(), dim=-1)
        return (logp.exp() * (logp - logq)).sum(-1).mean()
    if kind == "kd_rkl":                                  # KL(q || p): mode-seeking (MiniLLM's direction)
        logp = F.log_softmax(t_logits.float(), dim=-1)
        return (logq.exp() * (logq - logp)).sum(-1).mean()
    if kind == "kd_topk":                                 # forward KL over the teacher's top-k tokens only
        vals, idx = t_logits.float().topk(k, dim=-1)
        logp_k = F.log_softmax(vals, dim=-1)
        return (logp_k.exp() * (logp_k - logq.gather(-1, idx))).sum(-1).mean()
    raise ValueError(kind)


# ----------------------------------------------------------------------------- training
def train_student(job, train_items, tok, cfg, device, dev_set, teacher=None, park=None):
    """park: a model to move to CPU while this student trains, so it does not count in this job's GPU memory."""
    if park is not None and device.type == "cuda":
        park.to("cpu"); torch.cuda.empty_cache()
    try:
        return _train_student(job, train_items, tok, cfg, device, dev_set, teacher)
    finally:
        if park is not None and device.type == "cuda":
            park.to(device)


def _train_student(job, train_items, tok, cfg, device, dev_set, teacher=None):
    set_seed(cfg.seed)
    student = load_model(cfg.student, torch.float32, device)
    student.config.use_cache = False
    is_kd = job.startswith("kd_")
    micro = cfg.micro_batch_kd if is_kd else cfg.micro_batch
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
    log(cfg, f"[train] {job}: {len(train_items)} examples, micro {micro} x accum {accum}, {total} optimizer steps")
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
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    t_logits = teacher(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1][mask]
                kd = kd_term(job, s_logits, t_logits, cfg.topk)
                loss = (1 - cfg.kd_ratio) * lm + cfg.kd_ratio * kd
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
                log(cfg, f"  {job} ep{ep + 1} step {(gi + 1) // accum}/{steps_per_epoch} "
                         f"lm {run_lm / n_mb:.3f}" + (f" kd {run_kd / n_mb:.4f}" if is_kd else ""))
        sync(); ep_time = time.time() - t0
        train_seconds += ep_time
        val = generate(student, tok, [e["prompt"] for e in dev_set], cfg, cfg.gen_batch)
        val_rl = 100 * sum(rouge_l(p, e["refs"]) for p, e in zip(val, dev_set)) / len(dev_set)
        history.append({"epoch": ep + 1, "train_seconds": round(ep_time, 1), "lm_loss": round(run_lm / n_mb, 4),
                        "kd_loss": round(run_kd / n_mb, 5) if is_kd else None, "val_rougeL_greedy": round(val_rl, 2)})
        log(cfg, f"[train] {job} epoch {ep + 1}: {ep_time / 60:.1f} min, val R-L {val_rl:.2f}")
        if val_rl > best[0]:
            best = (val_rl, {k: v.detach().to("cpu", copy=True) for k, v in student.state_dict().items()}, ep + 1)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    student.load_state_dict(best[1])
    cost = {"train_seconds": round(train_seconds, 1), "train_minutes": round(train_seconds / 60, 2),
            "peak_gpu_mem_gb": round(peak, 2) if peak else None, "tokens_seen": tokens,
            "tokens_per_second": round(tokens / max(train_seconds, 1e-9), 1), "micro_batch": micro,
            "grad_accum": accum, "epochs": cfg.epochs, "best_epoch": best[2], "best_val_rougeL": round(best[0], 2),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    return student, cost, history


# ----------------------------------------------------------------------------- main
def save_results(cfg, results):
    path = os.path.join(cfg.out_dir, f"results_{cfg.run.replace(',', '+')}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        else:
            ap.add_argument(f"--{k}", type=type(v) if v is not None else str, default=v)
    cfg = ap.parse_args(argv)
    if cfg.run.upper() == "SMOKE":          # tiny end-to-end check of every job (~10-15 min on a T4)
        for k, v in SMOKE_OVERRIDES.items():
            setattr(cfg, k, v)
        cfg.out_dir = os.path.join(cfg.out_dir, "smoke")
    os.makedirs(cfg.out_dir, exist_ok=True)
    jobs = JOBS_BY_RUN.get(cfg.run.upper(), [j.strip() for j in cfg.run.split(",")])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(cfg, f"run {cfg.run}: jobs {jobs} on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    tok = load_tok(cfg)
    data = load_data(cfg)
    log(cfg, f"data: train {len(data['train'])}, dev {len(data['dev'])}, dolly_test {len(data['dolly_test'])}, selfinst {len(data['selfinst'])}")
    dev_set = data["dev"][:cfg.val_n]
    test_sets = {"dolly_test": data["dolly_test"], "selfinst": data["selfinst"]}
    gold_items = tokenize_pairs(data["train"], tok, cfg)
    log(cfg, f"tokenized train examples kept: {len(gold_items)}; mean length {sum(len(x[0]) for x in gold_items) / len(gold_items):.0f} tokens")

    results = {"config": vars(cfg), "jobs": {}}
    res_path = save_results(cfg, results)
    need_teacher = any(j in ("teacher_eval", "seqkd") or j.startswith("kd_") for j in jobs)
    teacher = None
    if need_teacher:
        sync(); t0 = time.time()
        teacher = load_model(cfg.teacher, torch.float16 if device.type == "cuda" else torch.float32, device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if device.type == "cuda":
            results["teacher_weights_gpu_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
        log(cfg, f"teacher loaded in {time.time() - t0:.0f}s ({sum(p.numel() for p in teacher.parameters()) / 1e6:.0f}M params)")

    for job in jobs:
        log(cfg, f"========== {job} ==========")
        entry = {}
        if job == "teacher_eval":
            entry["eval"] = evaluate(teacher, tok, test_sets, cfg, "teacher", cfg.teacher_gen_batch)
        elif job == "sft":
            st, cost, hist = train_student(job, gold_items, tok, cfg, device, dev_set, park=teacher)
            entry.update(cost=cost, history=hist, eval=evaluate(st, tok, test_sets, cfg, job, cfg.gen_batch))
            del st
        elif job == "seqkd":
            gen_path = os.path.join(cfg.out_dir, "seqkd_teacher_answers.jsonl")
            if os.path.exists(gen_path):
                gen = read_jsonl(gen_path); gen_seconds = gen[0].get("_gen_seconds_total")
                log(cfg, f"[seqkd] reusing {len(gen)} saved teacher answers")
            else:
                prompts = [e["prompt"] for e in data["train"]]
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                sync(); t0 = time.time()
                answers = generate(teacher, tok, prompts, cfg, cfg.teacher_gen_batch, do_sample=True, seed=cfg.seed)
                sync(); gen_seconds = time.time() - t0
                gen = [{"prompt": p, "response": a} for p, a in zip(prompts, answers)]
                gen[0]["_gen_seconds_total"] = round(gen_seconds, 1)
                with open(gen_path, "w") as f:
                    for g in gen:
                        f.write(json.dumps(g) + "\n")
                entry["teacher_generation"] = {
                    "seconds": round(gen_seconds, 1), "minutes": round(gen_seconds / 60, 2), "n_prompts": len(prompts),
                    "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None}
                log(cfg, f"[seqkd] teacher generated {len(gen)} answers in {gen_seconds / 60:.1f} min")
            pseudo = [{"prompt": g["prompt"], "response": g["response"], "refs": [g["response"]]}
                      for g in gen if g["response"].strip()]
            items = tokenize_pairs(pseudo, tok, cfg)
            st, cost, hist = train_student(job, items, tok, cfg, device, dev_set, park=teacher)
            cost["teacher_generation_seconds"] = gen_seconds
            cost["total_seconds_incl_generation"] = round((gen_seconds or 0) + cost["train_seconds"], 1)
            entry.update(cost=cost, history=hist, eval=evaluate(st, tok, test_sets, cfg, job, cfg.gen_batch))
            del st
        elif job.startswith("kd_"):
            st, cost, hist = train_student(job, gold_items, tok, cfg, device, dev_set, teacher=teacher)
            entry.update(cost=cost, history=hist, eval=evaluate(st, tok, test_sets, cfg, job, cfg.gen_batch))
            del st
        else:
            raise ValueError(f"unknown job {job}")
        results["jobs"][job] = entry
        res_path = save_results(cfg, results)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        log(cfg, f"[saved] {res_path}")
    log(cfg, "done.")
    return results


if __name__ == "__main__":
    main()
