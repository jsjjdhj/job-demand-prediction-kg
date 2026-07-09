"""Synthetic T-JobEdKG generator.

Reproduces the statistics of the T-JobEdKG temporal knowledge graph described in
Fettach et al. "Skill Demand Forecasting Using Temporal Knowledge Graph Embeddings"
(Table 1 + Section 3.1), since the original (built from proprietary Rekrute.com job
postings) is not publicly available.

The generator injects realistic, *learnable* temporal structure so that the TKG
embedding models have real signal to pick up (skills cluster by domain/sector,
some skills trend up over time, others trend down). This makes the downstream
case-study visualizations meaningful rather than noise.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Entity counts -- EXACT from paper Table 1 (total 55,718 nodes)
# ---------------------------------------------------------------------------
ENTITY_COUNTS = {
    "job_title": 9736,
    "hard_skill": 32824,
    "soft_skill": 21,
    "course": 10180,
    "location": 35,
    "recruiter": 2714,
    "sector": 133,
    "function": 75,
}
TOTAL_NODES = sum(ENTITY_COUNTS.values())  # 55,718
TARGET_N_RELATIONS = 1_296_374            # paper: 1,296,374 relations
N_JOB_POSTINGS = 99_676                  # paper: 99,676 job postings

# 12 relation types (paper Section 3.1 / Figure 2 metamodel)
RELATIONS = [
    "belongs_to",        # job -> recruiter
    "in_sector",         # job -> sector
    "located",           # job -> location
    "has_function",      # job -> function
    "requires",          # job -> hard_skill
    "needed_for",        # soft_skill -> job
    "co_occurs_with",    # hard_skill -> hard_skill
    "acquired_by",       # hard_skill -> course
    "provides",          # course -> hard_skill
    "favors",            # course -> job
    "recommended_for",    # course -> sector
    "similar_to",        # job -> job (job-title similarity via fuzzy matching)
]
N_RELATIONS = len(RELATIONS)

# Timestamp range: Nov 2005 -> Sep 2022 (paper)
START_DATE = np.datetime64("2005-11-01")
END_DATE = np.datetime64("2022-09-30")


# ---------------------------------------------------------------------------
# Domain structure: skills & sectors grouped into domains for learnable signal
# ---------------------------------------------------------------------------
DOMAINS = [
    "software_dev", "data_ai", "web_frontend", "sysadmin_network",
    "security", "cloud_devops", "database", "management_finance",
    "marketing_comm", "engineering", "consulting", "sales_hr",
]
N_DOMAINS = len(DOMAINS)

# Skill names (a pool to draw from per domain) -- gives readable case studies
SKILL_POOL = {
    "software_dev": ["Java", "Python", "C++", "C#", ".NET", "Go", "Rust", "Scala",
                     "software architecture", "version control", "Git"],
    "data_ai": ["data analysis", "machine learning", "deep learning", "statistics",
                "R", "SQL", "data mining", "natural language processing", "TensorFlow",
                "PyTorch", "big data", "Hadoop", "Spark", "data visualization"],
    "web_frontend": ["JavaScript", "React", "Angular", "Vue", "HTML", "CSS",
                     "Node.js", "TypeScript", "web development"],
    "sysadmin_network": ["Linux", "Windows Server", "network administration", "TCP/IP",
                         "DNS", "Active Directory", "virtualization"],
    "security": ["cybersecurity", "information security", "penetration testing",
                 "cryptography", "ISO 27001", "risk assessment"],
    "cloud_devops": ["AWS", "Azure", "Google Cloud", "Docker", "Kubernetes",
                     "CI/CD", "Terraform", "Ansible", "DevOps"],
    "database": ["MySQL", "PostgreSQL", "Oracle", "MongoDB", "Redis", "SQL Server",
                 "database administration"],
    "management_finance": ["project management", "Agile", "Scrum", "ITIL", "ERP",
                           "finance", "accounting", "SAP", "budgeting"],
    "marketing_comm": ["digital marketing", "SEO", "content marketing", "social media",
                       "Google Analytics", "communication"],
    "engineering": ["mechanical engineering", "electrical engineering", "AutoCAD",
                    "MATLAB", "CAD", "civil engineering"],
    "consulting": ["business analysis", "change management", "strategy",
                   "process improvement", "consulting"],
    "sales_hr": ["sales", "negotiation", "customer relationship", "recruitment",
                 "human resources", "training"],
}

# IT / consulting job titles for the case study (paper uses "Consulting Engineer
# in IT Management" and "Production Leader")
FEATURED_JOBS = {
    "Consulting Engineer in IT Management": "consulting",
    "Production Leader": "engineering",
    "Data Scientist": "data_ai",
    "Full Stack Developer": "software_dev",
    "DevOps Engineer": "cloud_devops",
    "Security Analyst": "security",
}

SOFT_SKILLS = [
    "teamwork", "communication", "leadership", "problem solving", "creativity",
    "adaptability", "time management", "critical thinking", "collaboration",
    "work under pressure", "analytical thinking", "autonomy", "initiative",
    "interpersonal skills", "organization", "flexibility", "responsibility",
    "decision making", "negotiation", "conflict management", "stress management",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
# 命名技能反向映射表 {entity_id: skill_name}，由 _assign_domains 填充
_NAMED_SKILL_MAP = {}


def _build_entity_tables(rng: np.random.Generator):
    """Build entity id tables and reverse lookups."""
    entities = []          # list of (entity_id, type, label)
    type_ranges = {}       # type -> (start, end) in entity array
    eid = 0
    for etype, n in ENTITY_COUNTS.items():
        start = eid
        for i in range(n):
            label = f"{etype}_{i}"
            entities.append((eid, etype, label))
            eid += 1
        type_ranges[etype] = (start, start + n)
    return entities, type_ranges


def _assign_domains(rng: np.random.Generator, type_ranges):
    """Assign each hard skill / job / sector / course to a domain."""
    domain_of = {}
    _NAMED_SKILL_MAP.clear()
    # hard skills: each skill belongs to a domain, skills drawn from SKILL_POOL
    hs_start, hs_end = type_ranges["hard_skill"]
    # expand skill pool so we have enough labels
    skill_labels = []
    for dom in DOMAINS:
        pool = SKILL_POOL[dom]
        # repeat pool with suffixes to reach a target count per domain
        n_per_domain = max(1, (hs_end - hs_start) // N_DOMAINS)
        for i in range(n_per_domain):
            skill_labels.append((pool[i] if i < len(pool) else f"{dom}_skill_{i}",
                                 dom))
    # pad/truncate to exact hard skill count
    skill_labels = skill_labels[: (hs_end - hs_start)]
    # if too few, pad
    while len(skill_labels) < (hs_end - hs_start):
        skill_labels.append((f"misc_skill_{len(skill_labels)}", rng.choice(DOMAINS)))
    for i, (lbl, dom) in enumerate(skill_labels):
        eid = hs_start + i
        domain_of[eid] = dom
        # 存储命名技能到反向映射表，供 _skill_name 查询
        if not lbl.startswith(f"{dom}_skill_") and not lbl.startswith("misc_skill_"):
            _NAMED_SKILL_MAP[eid] = lbl

    # jobs: assign domain (most jobs IT/consulting/engineering skewed)
    jt_start, jt_end = type_ranges["job_title"]
    job_domains = rng.choice(DOMAINS, size=jt_end - jt_start,
                             p=_job_domain_distribution())
    for i, dom in enumerate(job_domains):
        domain_of[jt_start + i] = dom

    # sectors: assign domains
    sec_start, sec_end = type_ranges["sector"]
    for i in range(sec_end - sec_start):
        domain_of[sec_start + i] = rng.choice(DOMAINS)

    # courses: assign domains (data_ai / software_dev heavier)
    co_start, co_end = type_ranges["course"]
    course_domains = rng.choice(DOMAINS, size=co_end - co_start,
                                p=_course_domain_distribution())
    for i, dom in enumerate(course_domains):
        domain_of[co_start + i] = dom

    return domain_of, job_domains, course_domains


def _job_domain_distribution():
    # skew toward IT-related domains
    w = np.array([14, 12, 10, 10, 8, 10, 8, 8, 6, 6, 5, 3], dtype=float)
    return w / w.sum()


def _course_domain_distribution():
    w = np.array([16, 16, 12, 8, 8, 12, 8, 6, 6, 2, 4, 2], dtype=float)
    return w / w.sum()


def _sample_timestamp(rng, n):
    """Sample n timestamps between START_DATE and END_DATE, skewed toward recent
    years (job postings grow over time). Returns datetime64[D] array."""
    # days since start
    total_days = (END_DATE - START_DATE).astype(int)  # ~6170 days
    # weight: linearly increasing toward recent
    x = rng.random(n)
    # power-law skew: x^0.6 biases toward recent
    days = (x ** 0.6 * total_days).astype(np.int64)
    days = np.clip(days, 0, total_days)
    return START_DATE + days


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------
def generate_t_jobedkg(seed: int = 42, verbose: bool = True):
    """Generate the synthetic T-JobEdKG.

    Returns:
        quads: np.ndarray of shape (N, 4) -> [head, relation, tail, timestamp_idx]
        ent2id, id2ent, rel2id, id2rel
        entity_types: np.ndarray mapping entity_id -> type index
        type_ranges: dict type -> (start,end)
        meta: dict with statistics
    """
    rng = np.random.default_rng(seed)
    entities, type_ranges = _build_entity_tables(rng)
    n_ent = len(entities)
    entity_types = np.zeros(n_ent, dtype=np.int32)
    for eid, etype, _ in entities:
        entity_types[eid] = {"job_title": 0, "hard_skill": 1, "soft_skill": 2,
                             "course": 3, "location": 4, "recruiter": 5,
                             "sector": 6, "function": 7}[etype]

    rel2id = {r: i for i, r in enumerate(RELATIONS)}
    id2rel = RELATIONS

    domain_of, job_domains, course_domains = _assign_domains(rng, type_ranges)

    jt_start, jt_end = type_ranges["job_title"]
    hs_start, hs_end = type_ranges["hard_skill"]
    ss_start, ss_end = type_ranges["soft_skill"]
    co_start, co_end = type_ranges["course"]
    loc_start, loc_end = type_ranges["location"]
    rec_start, rec_end = type_ranges["recruiter"]
    sec_start, sec_end = type_ranges["sector"]
    fn_start, fn_end = type_ranges["function"]

    # ---- sample 99,676 job postings -------------------------------------
    n_postings = N_JOB_POSTINGS
    # each posting: pick a job, recruiter, sector, location, function, date, skills
    job_idx = rng.integers(jt_start, jt_end, size=n_postings)
    recruiter_idx = rng.integers(rec_start, rec_end, size=n_postings)
    # sector biased by job domain
    job_dom_arr = np.array([domain_of[j] for j in job_idx])
    sector_idx = np.empty(n_postings, dtype=np.int64)
    for i in range(n_postings):
        # pick a sector whose domain often matches the job domain (70%) else random
        if rng.random() < 0.7:
            candidates = [s for s in range(sec_start, sec_end) if domain_of.get(s) == job_dom_arr[i]]
            sector_idx[i] = rng.choice(candidates) if candidates else rng.integers(sec_start, sec_end)
        else:
            sector_idx[i] = rng.integers(sec_start, sec_end)
    location_idx = rng.integers(loc_start, loc_end, size=n_postings)
    function_idx = rng.integers(fn_start, fn_end, size=n_postings)
    post_dates = _sample_timestamp(rng, n_postings)
    ts_idx = (post_dates - START_DATE).astype(np.int64).astype(np.int32)  # days since start

    # ---- build quadruples (h, r, t, ts) --------------------------------
    quads = []
    # 1. belongs_to (job -> recruiter)
    for i in range(n_postings):
        quads.append((job_idx[i], rel2id["belongs_to"], recruiter_idx[i], ts_idx[i]))
    # 2. in_sector (job -> sector)
    for i in range(n_postings):
        quads.append((job_idx[i], rel2id["in_sector"], sector_idx[i], ts_idx[i]))
    # 3. located (job -> location)
    for i in range(n_postings):
        quads.append((job_idx[i], rel2id["located"], location_idx[i], ts_idx[i]))
    # 4. has_function (job -> function)
    for i in range(n_postings):
        quads.append((job_idx[i], rel2id["has_function"], function_idx[i], ts_idx[i]))

    # 5. requires (job -> hard_skill): 4-10 skills per posting, domain-matched
    n_skills_per_post = rng.integers(4, 11, size=n_postings)
    # temporal trend weights: define per-skill trend so 'data analysis','machine learning' rise
    trend_skills = _trend_skill_set()
    requires_quads = []
    cooccur_pairs = []
    for i in range(n_postings):
        dom = job_dom_arr[i]
        # 70% skills from same domain, 30% random
        n_sk = n_skills_per_post[i]
        n_match = int(n_sk * 0.7)
        # candidate skills of this domain
        dom_skills = np.where(np.array([domain_of.get(s) == dom for s in range(hs_start, hs_end)]))[0] + hs_start
        if len(dom_skills) == 0 or n_match == 0:
            chosen = rng.integers(hs_start, hs_end, size=n_sk)
        else:
            chosen_match = rng.choice(dom_skills, size=min(n_match, len(dom_skills)), replace=False)
            chosen_rand = rng.integers(hs_start, hs_end, size=n_sk - len(chosen_match))
            chosen = np.concatenate([chosen_match, chosen_rand])
        chosen = np.unique(chosen)
        # temporal trend: boost probability of trending skills in later years
        ts = ts_idx[i]
        year_frac = ts / ((END_DATE - START_DATE).astype(int))
        kept = []
        for s in chosen:
            sname = _skill_name(s, domain_of)
            trend = trend_skills.get(sname, 0.0)
            # acceptance probability rises/falls with trend over time
            p_accept = 0.5 + 0.5 * trend * (year_frac - 0.5)
            p_accept = float(np.clip(p_accept, 0.1, 0.95))
            if rng.random() < p_accept:
                kept.append(s)
        if len(kept) == 0:
            kept = [chosen[0]]
        for s in kept:
            requires_quads.append((job_idx[i], rel2id["requires"], int(s), ts))
        # co-occurrence pairs among chosen skills
        if len(kept) >= 2:
            for a in range(len(kept)):
                for b in range(a + 1, len(kept)):
                    if rng.random() < 0.3:
                        cooccur_pairs.append((kept[a], kept[b], ts))

    quads.extend(requires_quads)

    # 6. needed_for (soft_skill -> job): 1-3 soft skills per posting
    for i in range(n_postings):
        n_soft = rng.integers(1, 4)
        soft = rng.integers(ss_start, ss_end, size=n_soft)
        for s in soft:
            quads.append((int(s), rel2id["needed_for"], job_idx[i], ts_idx[i]))

    # 7. co_occurs_with (hard_skill -> hard_skill)
    # dedupe cooccur pairs, keep timestamp
    if cooccur_pairs:
        for a, b, t in cooccur_pairs:
            quads.append((a, rel2id["co_occurs_with"], b, t))

    # 8. & 9. acquired_by / provides (course <-> hard_skill), course domain-matched
    n_course_links = 60000
    for _ in range(n_course_links):
        c = rng.integers(co_start, co_end)
        cdom = domain_of.get(int(c), rng.choice(DOMAINS))
        dom_skills = np.where(np.array([domain_of.get(s) == cdom for s in range(hs_start, hs_end)]))[0] + hs_start
        s = rng.choice(dom_skills) if len(dom_skills) else rng.integers(hs_start, hs_end)
        t = rng.integers(0, (END_DATE - START_DATE).astype(int))
        quads.append((int(s), rel2id["acquired_by"], int(c), t))
        quads.append((int(c), rel2id["provides"], int(s), t))

    # 10. favors (course -> job)
    n_favors = 40000
    for _ in range(n_favors):
        c = rng.integers(co_start, co_end)
        j = rng.integers(jt_start, jt_end)
        t = rng.integers(0, (END_DATE - START_DATE).astype(int))
        quads.append((int(c), rel2id["favors"], int(j), t))

    # 11. recommended_for (course -> sector)
    n_rec = 20000
    for _ in range(n_rec):
        c = rng.integers(co_start, co_end)
        s = rng.integers(sec_start, sec_end)
        t = rng.integers(0, (END_DATE - START_DATE).astype(int))
        quads.append((int(c), rel2id["recommended_for"], int(s), t))

    # 12. similar_to (job -> job): fuzzy matching, jobs of same domain
    n_sim = 30000
    for _ in range(n_sim):
        j1 = rng.integers(jt_start, jt_end)
        j2 = rng.integers(jt_start, jt_end)
        t = rng.integers(0, (END_DATE - START_DATE).astype(int))
        quads.append((int(j1), rel2id["similar_to"], int(j2), t))

    quads_arr = np.array(quads, dtype=np.int64)
    # shuffle
    rng.shuffle(quads_arr)

    # ---- If we're under target, top up with extra requires/acquired_by ----
    deficit = TARGET_N_RELATIONS - len(quads_arr)
    if deficit > 0:
        extra = []
        for _ in range(deficit):
            j = rng.integers(jt_start, jt_end)
            s = rng.integers(hs_start, hs_end)
            t = rng.integers(0, (END_DATE - START_DATE).astype(int))
            extra.append((int(j), rel2id["requires"], int(s), t))
        extra_arr = np.array(extra, dtype=np.int64)
        quads_arr = np.concatenate([quads_arr, extra_arr])
        rng.shuffle(quads_arr)
    # if over target, truncate
    if len(quads_arr) > TARGET_N_RELATIONS:
        quads_arr = quads_arr[:TARGET_N_RELATIONS]

    meta = {
        "n_entities": n_ent,
        "n_relations": N_RELATIONS,
        "n_quads": len(quads_arr),
        "entity_counts": ENTITY_COUNTS,
        "relations": RELATIONS,
        "type_ranges": type_ranges,
        "start_date": str(START_DATE),
        "end_date": str(END_DATE),
        "ts_unit": "days since start",
        "domain_of": domain_of,
        "named_skill_map": dict(_NAMED_SKILL_MAP),
    }
    if verbose:
        print(f"[data] entities={n_ent} relations={N_RELATIONS} quads={len(quads_arr)}")
        print(f"[data] target quads={TARGET_N_RELATIONS} -> got {len(quads_arr)}")
    return quads_arr, entity_types, type_ranges, rel2id, id2rel, meta


# ---------------------------------------------------------------------------
# Featured skill mapping for case study
# ---------------------------------------------------------------------------
_TREND = {
    # name -> trend slope (positive = rising demand over time)
    "data analysis": +0.8,
    "machine learning": +1.0,
    "deep learning": +1.0,
    "Python": +0.7,
    "PyTorch": +1.0,
    "TensorFlow": +0.9,
    "big data": +0.6,
    "Spark": +0.5,
    "cloud_devops": +0.5,
    "AWS": +0.8,
    "Azure": +0.7,
    "Docker": +0.8,
    "Kubernetes": +0.9,
    "DevOps": +0.8,
    # declining
    "Java": -0.6,
    "C++": -0.3,
    ".NET": -0.4,
    "C#": -0.3,
    "AutoCAD": -0.2,
    "SAP": -0.1,
    "risk management": -0.4,  # paper: gérer les risques declines in 2023
}


def _trend_skill_set():
    return _TREND


# hard_skill 实体 id 起始位置（job_title 之后）
HS_START = ENTITY_COUNTS["job_title"]

# map skill entity id -> readable name (best effort)
_SKILL_ID_NAME_CACHE = {}
def _skill_name(sid, domain_of):
    if sid in _SKILL_ID_NAME_CACHE:
        return _SKILL_ID_NAME_CACHE[sid]
    # 优先查询命名技能映射表
    if sid in _NAMED_SKILL_MAP:
        name = _NAMED_SKILL_MAP[sid]
    else:
        dom = domain_of.get(sid)
        name = f"{dom}_skill_{sid}" if dom else f"skill_{sid}"
    _SKILL_ID_NAME_CACHE[sid] = name
    return name


# ---------------------------------------------------------------------------
# Time-based split (train < 2019, val 2019-2020, test 2020-2022)
# ---------------------------------------------------------------------------
def time_split(quads, entity_types, start_date=START_DATE, end_date=END_DATE,
               train_until="2019-01-01", val_until="2020-07-01"):
    total_days = (end_date - start_date).astype(int)
    train_cut = (np.datetime64(train_until) - start_date).astype(int)
    val_cut = (np.datetime64(val_until) - start_date).astype(int)
    ts = quads[:, 3]
    train = quads[ts < train_cut]
    val = quads[(ts >= train_cut) & (ts < val_cut)]
    test = quads[ts >= val_cut]
    return train, val, test


CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache")


def load_or_generate(seed: int = 42, verbose: bool = True):
    """Load cached synthetic T-JobEdKG if available, else generate + cache."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"tjobedkg_s{seed}.npz")
    if os.path.exists(path):
        if verbose:
            print(f"[data] loading cached KG from {path}")
        z = np.load(path, allow_pickle=True)
        meta_raw = z["meta"].item()
        # 检查缓存是否包含 domain_of（旧版缓存不包含，需重新生成）
        if "domain_of" not in meta_raw:
            if verbose:
                print("[data] old cache format (no domain_of), regenerating...")
            os.remove(path)
        else:
            quads = z["quads"]
            etypes = z["entity_types"]
            type_ranges = {k: (int(v[0]), int(v[1])) for k, v in z["type_ranges"].item().items()}
            id2rel = list(z["id2rel"])
            rel2id = {r: i for i, r in enumerate(id2rel)}
            meta = {k: (v.item() if hasattr(v, "item") else v) for k, v in meta_raw.items()}
            meta["type_ranges"] = type_ranges
            meta["relations"] = id2rel
            # 恢复命名技能映射表到模块级变量
            _NAMED_SKILL_MAP.clear()
            _NAMED_SKILL_MAP.update(meta.get("named_skill_map", {}))
            if verbose:
                print(f"[data] entities={len(etypes)} relations={len(id2rel)} quads={len(quads)}")
            return quads, etypes, type_ranges, rel2id, id2rel, meta
    quads, etypes, tranges, rel2id, id2rel, meta = generate_t_jobedkg(seed=seed, verbose=verbose)
    np.savez(path, quads=quads, entity_types=etypes,
             type_ranges=np.array(tranges, dtype=object),
             id2rel=np.array(id2rel, dtype=object),
             meta=np.array(meta, dtype=object))
    if verbose:
        print(f"[data] cached KG saved to {path}")
    return quads, etypes, tranges, rel2id, id2rel, meta


if __name__ == "__main__":
    quads, etypes, tranges, rel2id, id2rel, meta = load_or_generate(seed=42)
    train, val, test = time_split(quads, etypes)
    print(f"train={len(train)} val={len(val)} test={len(test)}")
    print("relation counts:")
    ids, counts = np.unique(quads[:, 1], return_counts=True)
    for i, c in zip(ids, counts):
        print(f"  {id2rel[i]}: {c}")
