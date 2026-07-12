# -*- coding: utf-8 -*-
"""中文新兴信息岗位 TKG 数据生成与 2026 预测 — 库函数与常量。

依据《实验数据集要求.md》：8 实体 / 12 关系 / 四元组 [head,rel,tail,day-index]
/ domain_of 持久化 / 命名技能唯一 ID。
"""
from __future__ import annotations
import os
import json
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
RESULTS_DIR = os.path.join(HERE, "results")
FIG_DIR = os.path.join(HERE, "figures")
for _d in (DATA_DIR, RESULTS_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "job_postings_cn.csv")
ENT_PATH = os.path.join(DATA_DIR, "entities_cn.json")
TKG_PATH = os.path.join(DATA_DIR, "tkg_quads_cn.npz")
VALID_PATH = os.path.join(DATA_DIR, "validation_report.json")
PRED_JSON = os.path.join(RESULTS_DIR, "predict_2026.json")
TREND_JSON = os.path.join(RESULTS_DIR, "trend_analysis.json")
REPORT_MD = os.path.join(RESULTS_DIR, "predict_2026_report.md")

ENTITY_TYPES = ["job_title", "hard_skill", "soft_skill", "course",
                "location", "recruiter", "sector", "function"]
RELATIONS = ["belongs_to", "in_sector", "located", "has_function",
             "requires", "needed_for", "co_occurs_with", "acquired_by",
             "provides", "favors", "recommended_for", "similar_to"]
REL2ID = {r: i for i, r in enumerate(RELATIONS)}
ID2REL = RELATIONS

START_DATE = np.datetime64("2020-01-01")
END_DATE = np.datetime64("2025-12-31")
TOTAL_DAYS = int((END_DATE - START_DATE).astype(int))
TARGET_YEAR = 2026

DOMAINS = ["software_dev", "data_ai", "web_frontend", "sysadmin_network",
           "security", "cloud_devops", "database", "management_finance",
           "marketing_comm", "engineering", "consulting", "sales_hr"]

FEATURED_JOBS_CN = {
    "大模型算法工程师": "data_ai", "提示词工程师": "data_ai",
    "AIGC产品经理": "consulting", "AI训练师": "data_ai",
    "智能体开发工程师": "software_dev", "数据标注工程师": "data_ai",
    "MLOps工程师": "cloud_devops", "云原生开发工程师": "cloud_devops",
    "低代码开发工程师": "software_dev", "隐私计算工程师": "security",
    "区块链开发工程师": "software_dev", "数字孪生工程师": "engineering",
    "边缘计算工程师": "sysadmin_network", "RPA开发工程师": "software_dev",
    "数据安全工程师": "security", "推荐算法工程师": "data_ai",
    "自然语言处理工程师": "data_ai", "计算机视觉工程师": "data_ai",
    "知识图谱工程师": "data_ai", "元宇宙开发工程师": "software_dev",
    "全栈开发工程师": "software_dev", "数据科学家": "data_ai",
    "DevOps工程师": "cloud_devops", "安全分析师": "security",
}

SKILL_POOL_CN = {
    "software_dev": ["Python", "Java", "Go", "Rust", "微服务", "分布式系统",
                     "低代码开发", "RPA开发", "区块链", "智能合约"],
    "data_ai": ["大模型微调", "提示词工程", "RAG", "LangChain", "Transformer",
                "深度学习", "机器学习", "自然语言处理", "计算机视觉", "知识图谱",
                "强化学习", "数据标注", "推荐算法", "Python", "PyTorch", "TensorFlow",
                "向量数据库", "Agent开发", "AIGC"],
    "web_frontend": ["React", "Vue", "TypeScript", "Web3", "元宇宙开发"],
    "sysadmin_network": ["Linux", "边缘计算", "网络运维", "TCP/IP"],
    "security": ["隐私计算", "联邦学习", "数据安全", "渗透测试", "密码学", "ISO27001"],
    "cloud_devops": ["Docker", "Kubernetes", "MLOps", "云原生", "CI/CD", "Terraform",
                     "AWS", "阿里云", "腾讯云", "华为云"],
    "database": ["MySQL", "PostgreSQL", "MongoDB", "向量数据库", "数据治理"],
    "management_finance": ["项目管理", "Agile", "Scrum", "ITIL", "ERP"],
    "marketing_comm": ["数字营销", "SEO", "内容运营", "AIGC内容"],
    "engineering": ["数字孪生", "AutoCAD", "MATLAB", "工业互联网"],
    "consulting": ["业务分析", "变革管理", "战略规划", "流程优化", "AIGC产品"],
    "sales_hr": ["销售", "客户运营", "招聘", "培训"],
}

SOFT_SKILLS_CN = [
    "团队协作", "沟通能力", "领导力", "问题解决", "创造力",
    "适应能力", "时间管理", "批判性思维", "协作精神", "抗压能力",
    "分析思维", "自主性", "主动性", "人际交往", "组织能力",
    "灵活性", "责任心", "决策能力", "谈判能力", "冲突管理", "情绪管理",
]

LOCATIONS_CN = ["北京", "上海", "深圳", "杭州", "广州", "成都", "南京",
                "武汉", "西安", "苏州", "长沙", "重庆", "合肥", "厦门"]
SECTORS_CN = ["互联网", "人工智能", "金融科技", "智能制造", "电子商务",
              "企业服务", "教育科技", "医疗健康", "汽车出行", "元宇宙",
              "区块链", "网络安全", "云计算", "大数据", "物联网"]
FUNCTIONS_CN = ["研发", "算法", "产品", "运维", "数据", "安全",
                "架构", "测试", "工程", "咨询"]
RECRUITERS_CN = [
    "字节跳动", "腾讯", "阿里巴巴", "百度", "华为", "美团", "京东", "网易",
    "商汤科技", "旷视科技", "依图科技", "第四范式", "智谱AI", "百川智能",
    "月之暗面", "MiniMax", "阶跃星辰", "科大讯飞", "小米", "OPPO", "vivo",
    "平安科技", "招银云创", "蚂蚁集团", "滴滴", "快手", "哔哩哔哩", "拼多多",
    "联想", "海尔", "格力", "大疆", "小鹏汽车", "蔚来", "理想汽车",
]
COURSES_CN = {
    "data_ai": ["大模型实战课", "LLM微调训练营", "Prompt工程精讲", "RAG系统构建",
                "Transformer原理", "强化学习入门", "知识图谱工程"],
    "software_dev": ["云原生开发", "微服务架构", "区块链开发", "RPA开发实战"],
    "cloud_devops": ["MLOps实践", "Kubernetes进阶", "DevOps工程师认证"],
    "security": ["隐私计算导论", "数据安全合规", "渗透测试实战"],
    "engineering": ["数字孪生建模", "工业互联网平台"],
    "web_frontend": ["Web3开发", "元宇宙前端"],
    "consulting": ["AIGC产品设计", "业务分析认证"],
}

TREND = {
    "大模型微调": +1.0, "提示词工程": +1.0, "RAG": +0.9, "LangChain": +0.9,
    "Agent开发": +1.0, "AIGC": +0.9, "向量数据库": +0.8, "MLOps": +0.8,
    "云原生": +0.7, "隐私计算": +0.6, "数字孪生": +0.5, "强化学习": +0.7,
    "知识图谱": +0.6, "PyTorch": +0.5, "Java": -0.5, "RPA开发": -0.3,
}

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


def log(msg):
    print(msg, flush=True)


def date_to_dayidx(d):
    return int((np.datetime64(d) - START_DATE).astype(np.int64))


def dayidx_to_date(idx):
    return (START_DATE + np.timedelta64(int(idx), "D")).astype(str)


def sample_skills_by_trend(pool, year):
    year_frac = (year - 2020) / 5.0
    weights = []
    for sk in pool:
        t = TREND.get(sk, 0.0)
        p = 0.5 + 0.5 * t * (year_frac - 0.5)
        p = max(0.1, min(0.95, p))
        weights.append(p)
    weights = np.array(weights)
    weights = weights / weights.sum()
    idx = np.random.choice(len(pool), size=len(pool), replace=False, p=weights)
    return [pool[i] for i in idx]


def build_entity_tables(df):
    job_titles = sorted(df["job_title"].unique().tolist())
    hard_skills = sorted(set(s for s in df["hard_skills"] if s) |
                         {sk for pool in SKILL_POOL_CN.values() for sk in pool})
    soft_skills = SOFT_SKILLS_CN[:]
    courses = sorted({c for pool in COURSES_CN.values() for c in pool})
    locations = sorted(df["location"].unique().tolist())
    recruiters = sorted(df["recruiter"].unique().tolist())
    sectors = sorted(df["sector"].unique().tolist())
    functions = sorted(df["function"].unique().tolist())

    type_ranges = {}
    eid = 0
    entity_id_map = {}
    domain_of = {}
    named_skill_map = {}

    def alloc(etype, names):
        nonlocal eid
        start = eid
        for nm in names:
            entity_id_map[(etype, nm)] = eid
            eid += 1
        type_ranges[etype] = (start, start + len(names))

    alloc("job_title", job_titles)
    alloc("hard_skill", hard_skills)
    alloc("soft_skill", soft_skills)
    alloc("course", courses)
    alloc("location", locations)
    alloc("recruiter", recruiters)
    alloc("sector", sectors)
    alloc("function", functions)

    for nm in job_titles:
        domain_of[entity_id_map[("job_title", nm)]] = FEATURED_JOBS_CN[nm]
    for nm in hard_skills:
        e = entity_id_map[("hard_skill", nm)]
        for dom, pool in SKILL_POOL_CN.items():
            if nm in pool:
                domain_of[e] = dom
                break
        else:
            domain_of[e] = "software_dev"
        named_skill_map[e] = nm
    for nm in sectors:
        domain_of[entity_id_map[("sector", nm)]] = "consulting"
    for nm in courses:
        e = entity_id_map[("course", nm)]
        for dom, pool in COURSES_CN.items():
            if nm in pool:
                domain_of[e] = dom
                break
        else:
            domain_of[e] = "data_ai"

    return {
        "type_ranges": {k: list(v) for k, v in type_ranges.items()},
        "entity_id_map": {f"{t}|{nm}": i for (t, nm), i in entity_id_map.items()},
        "domain_of": {str(k): v for k, v in domain_of.items()},
        "named_skill_map": {str(k): v for k, v in named_skill_map.items()},
        "counts": {t: type_ranges[t][1] - type_ranges[t][0] for t in type_ranges},
        "total_entities": eid,
    }


def stage1_generate_dataset():
    log("\n" + "=" * 70)
    log("Stage 1: 生成 2020-2025 每年 100 条中文新兴信息岗位数据")
    log("=" * 70)
    rows = []
    job_id_counter = 0
    for year in range(2020, 2026):
        for _ in range(100):
            job_name = random.choice(list(FEATURED_JOBS_CN.keys()))
            domain = FEATURED_JOBS_CN[job_name]
            d0 = date(year, 1, 1)
            days_span = (date(year, 12, 31) - d0).days
            post_date = d0 + timedelta(days=random.randint(0, days_span))
            pool = SKILL_POOL_CN[domain]
            n_skills = random.randint(3, 6)
            chosen = sample_skills_by_trend(pool, year)[:n_skills]
            n_soft = random.randint(1, 3)
            soft = random.sample(SOFT_SKILLS_CN, n_soft)
            rows.append({
                "job_id": job_id_counter, "job_title": job_name, "domain": domain,
                "post_date": post_date.isoformat(), "year": year,
                "recruiter": random.choice(RECRUITERS_CN),
                "location": random.choice(LOCATIONS_CN),
                "sector": random.choice(SECTORS_CN),
                "function": random.choice(FUNCTIONS_CN),
                "hard_skills": "|".join(chosen),
                "soft_skills": "|".join(soft),
            })
            job_id_counter += 1
    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    log(f"[1.1] 招聘记录: {len(df)} 条 -> {CSV_PATH}")
    log(f"      年份分布: {df['year'].value_counts().sort_index().to_dict()}")
    log(f"      岗位类型数: {df['job_title'].nunique()}  城市数: {df['location'].nunique()}")
    entities = build_entity_tables(df)
    with open(ENT_PATH, "w", encoding="utf-8") as f:
        json.dump(entities, f, ensure_ascii=False, indent=2)
    log(f"[1.2] 关联实体表 -> {ENT_PATH}")
    for t, (s, e) in entities["type_ranges"].items():
        log(f"        {t}: [{s}, {e}) 共 {e - s} 个")
    return df, entities


def stage2_build_tkg(df, entities):
    log("\n" + "=" * 70)
    log("Stage 2: 构建 TKG 四元组 [head_id, relation_id, tail_id, timestamp_idx]")
    log("=" * 70)
    emap = entities["entity_id_map"]
    tranges = {k: tuple(v) for k, v in entities["type_ranges"].items()}

    def eid(typ, nm):
        return emap[f"{typ}|{nm}"]

    quads = []

    def add(ht, h, rt, t, ts):
        quads.append([eid(ht, h), REL2ID[rt] if isinstance(rt, str) else rt,
                      eid(rt2 if (rt2 := rt) else rt, t) if False else eid(rt_t[rt], t), ts])

    # 上面 add 写法过于绕，重写为直接关系名+尾类型
    REL_TAIL_TYPE = {
        "belongs_to": "recruiter", "in_sector": "sector", "located": "location",
        "has_function": "function", "requires": "hard_skill", "needed_for": "job_title",
        "co_occurs_with": "hard_skill", "acquired_by": "course", "provides": "hard_skill",
        "favors": "job_title", "recommended_for": "sector", "similar_to": "job_title",
    }

    def addq(head_type, head, rel, tail_type, tail, ts):
        quads.append([eid(head_type, head), REL2ID[rel], eid(tail_type, tail), ts])

    for _, row in df.iterrows():
        ts = date_to_dayidx(row["post_date"])
        job = row["job_title"]
        addq("job_title", job, "belongs_to", "recruiter", row["recruiter"], ts)
        addq("job_title", job, "in_sector", "sector", row["sector"], ts)
        addq("job_title", job, "located", "location", row["location"], ts)
        addq("job_title", job, "has_function", "function", row["function"], ts)
        hards = [s for s in str(row["hard_skills"]).split("|") if s]
        for sk in hards:
            addq("job_title", job, "requires", "hard_skill", sk, ts)
        softs = [s for s in str(row["soft_skills"]).split("|") if s]
        for sk in softs:
            addq("soft_skill", sk, "needed_for", "job_title", job, ts)
        if len(hards) >= 2:
            for i in range(len(hards)):
                for j in range(i + 1, len(hards)):
                    addq("hard_skill", hards[i], "co_occurs_with", "hard_skill", hards[j], ts)

    for dom, courses in COURSES_CN.items():
        ts_default = date_to_dayidx("2023-06-15")
        for c in courses:
            same = SKILL_POOL_CN.get(dom, [])
            for sk in same[:3]:
                addq("course", c, "provides", "hard_skill", sk, ts_default)
                addq("hard_skill", sk, "acquired_by", "course", c, ts_default)
            for j, d in FEATURED_JOBS_CN.items():
                if d == dom:
                    addq("course", c, "favors", "job_title", j, ts_default)
            addq("course", c, "recommended_for", "sector", "人工智能", ts_default)

    by_dom = {}
    for j, d in FEATURED_JOBS_CN.items():
        by_dom.setdefault(d, []).append(j)
    ts_sim = date_to_dayidx("2023-01-01")
    for d, jobs in by_dom.items():
        for i in range(len(jobs)):
            for j in range(i + 1, len(jobs)):
                addq("job_title", jobs[i], "similar_to", "job_title", jobs[j], ts_sim)

    quads = np.array(quads, dtype=np.int64)
    n_ent = entities["total_entities"]
    entity_types = np.zeros(n_ent, dtype=np.int32)
    for t, (s, e) in tranges.items():
        entity_types[s:e] = ENTITY_TYPES.index(t)

    meta = {
        "n_entities": n_ent, "n_relations": len(RELATIONS),
        "n_quads": int(len(quads)), "entity_types": ENTITY_TYPES,
        "relations": RELATIONS, "type_ranges": entities["type_ranges"],
        "start_date": str(START_DATE), "end_date": str(END_DATE),
        "total_days": TOTAL_DAYS, "ts_unit": "days since start",
        "domain_of": entities["domain_of"],
        "named_skill_map": entities["named_skill_map"],
        "target_year": TARGET_YEAR, "data_lang": "zh-CN",
        "n_job_postings": int(len(df)),
    }
    np.savez(TKG_PATH, quads=quads, entity_types=entity_types,
             id2rel=np.array(ID2REL, dtype=object),
             meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
    log(f"[2.1] 四元组总数: {len(quads)}")
    log(f"[2.2] 实体总数: {n_ent}")
    log(f"[2.3] 时间戳: [{int(quads[:,3].min())},{int(quads[:,3].max())}] "
        f"-> {dayidx_to_date(quads[:,3].min())} ~ {dayidx_to_date(quads[:,3].max())}")
    rel_count = {}
    for q in quads:
        rel_count[ID2REL[int(q[1])]] = rel_count.get(ID2REL[int(q[1])], 0) + 1
    log("[2.4] 关系分布:")
    for r, c in sorted(rel_count.items(), key=lambda x: -x[1]):
        log(f"        {r}: {c}")
    log(f"[2.5] TKG 缓存 -> {TKG_PATH}")
    return quads, entity_types, meta


def stage3_validate(df, entities, quads, entity_types, meta):
    log("\n" + "=" * 70)
    log("Stage 3: 数据完整性验证")
    log("=" * 70)
    checks = []
    tranges = {k: tuple(v) for k, v in entities["type_ranges"].items()}
    n_ent = entities["total_entities"]

    def chk(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    chk("实体ID从0连续到总数",
        n_ent == sum(e - s for s, e in tranges.values()), f"total={n_ent}")
    h_ok = (quads[:, 0].min() >= 0) and (quads[:, 0].max() < n_ent)
    t_ok = (quads[:, 2].min() >= 0) and (quads[:, 2].max() < n_ent)
    chk("head/tail ID 在 [0, n_entities)", h_ok and t_ok,
        f"head[{int(quads[:,0].min())},{int(quads[:,0].max())}] "
        f"tail[{int(quads[:,2].min())},{int(quads[:,2].max())}]")
    r_ok = (quads[:, 1].min() >= 0) and (quads[:, 1].max() < len(RELATIONS))
    chk("relation ID 在 [0, 12)", r_ok, f"rel[{int(quads[:,1].min())},{int(quads[:,1].max())}]")
    ts_min, ts_max = int(quads[:, 3].min()), int(quads[:, 3].max())
    chk(f"timestamp_idx 在 [0, {TOTAL_DAYS}]",
        ts_min >= 0 and ts_max <= TOTAL_DAYS,
        f"ts[{ts_min},{ts_max}] -> {dayidx_to_date(ts_min)} ~ {dayidx_to_date(ts_max)}")

    rel_ht = {
        "belongs_to": ("job_title", "recruiter"), "in_sector": ("job_title", "sector"),
        "located": ("job_title", "location"), "has_function": ("job_title", "function"),
        "requires": ("job_title", "hard_skill"), "needed_for": ("soft_skill", "job_title"),
        "co_occurs_with": ("hard_skill", "hard_skill"), "acquired_by": ("hard_skill", "course"),
        "provides": ("course", "hard_skill"), "favors": ("course", "job_title"),
        "recommended_for": ("course", "sector"), "similar_to": ("job_title", "job_title"),
    }
    ts_ = {t: tranges[t][0] for t in tranges}
    te_ = {t: tranges[t][1] for t in tranges}
    cok = True
    bad = []
    for q in quads:
        h, r, t, _ = [int(x) for x in q]
        ht, tt = rel_ht[ID2REL[r]]
        if not (ts_[ht] <= h < te_[ht]):
            cok = False
            if len(bad) < 3: bad.append(f"{ID2REL[r]} head {h} not {ht}")
            continue
        if not (ts_[tt] <= t < te_[tt]):
            cok = False
            if len(bad) < 3: bad.append(f"{ID2REL[r]} tail {t} not {tt}")
    chk("头尾实体类型约束", cok, "; ".join(bad) or "全部匹配")
    chk("domain_of 已持久化", len(meta["domain_of"]) > 0, f"{len(meta['domain_of'])} 条")
    chk("named_skill_map 已持久化", len(meta["named_skill_map"]) > 0,
        f"{len(meta['named_skill_map'])} 条")
    dup = len(set(meta["named_skill_map"].values())) == len(meta["named_skill_map"])
    chk("命名技能ID唯一", dup,
        f"{len(set(meta['named_skill_map'].values()))} 唯一 / {len(meta['named_skill_map'])} 总数")
    chk("招聘记录=600(每年100)", len(df) == 600, f"{len(df)} 条")
    yr = df["year"].value_counts().sort_index().to_dict()
    chk("每年恰好100条", all(v == 100 for v in yr.values()), str(yr))
    train_n = int((df["year"] < 2024).sum())
    val_n = int((df["year"] == 2024).sum())
    test_n = int((df["year"] == 2025).sum())
    chk("时间切分 train(<2024)/val(2024)/test(2025)",
        test_n > 0 and train_n > 0, f"train={train_n} val={val_n} test={test_n}")

    report = {"checks": checks,
              "n_pass": sum(1 for c in checks if c["passed"]),
              "n_fail": sum(1 for c in checks if not c["passed"]),
              "year_counts": yr, "type_ranges": entities["type_ranges"],
              "total_entities": n_ent, "total_quads": int(len(quads))}
    with open(VALID_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    log(f"\n[3.x] 验证报告 -> {VALID_PATH} (PASS={report['n_pass']} / FAIL={report['n_fail']})")
    return report


def stage4_trend_analysis(df, entities):
    log("\n" + "=" * 70)
    log("Stage 4: 趋势分析（技能需求时间序列 + 趋势拟合）")
    log("=" * 70)
    years = list(range(2020, 2026))
    skill_year = {}
    for _, row in df.iterrows():
        yr = int(row["year"])
        for sk in str(row["hard_skills"]).split("|"):
            if sk:
                skill_year.setdefault(sk, {}).setdefault(yr, 0)
                skill_year[sk][yr] += 1
    trends = {}
    for sk, yd in skill_year.items():
        series = [yd.get(y, 0) for y in years]
        x = np.array(years); y = np.array(series, dtype=float)
        if y.sum() == 0:
            continue
        a, b = np.polyfit(x, y, 1)
        trends[sk] = {"series": series, "total": int(y.sum()),
                      "slope": float(a), "intercept": float(b),
                      "trend_score": float(a / (y.mean() + 1e-8))}
    up = sorted(trends.items(), key=lambda kv: -kv[1]["trend_score"])
    log("[4.1] 技能需求趋势(降序):")
    for sk, info in up[:15]:
        log(f"        {sk}: {info['series']} total={info['total']} "
            f"slope={info['slope']:.2f} score={info['trend_score']:.3f}")

    job_year = {}
    for _, row in df.iterrows():
        job_year.setdefault(row["job_title"], {}).setdefault(int(row["year"]), 0)
        job_year[row["job_title"]][int(row["year"])] += 1
    job_trends = {}
    for job, yd in job_year.items():
        series = [yd.get(y, 0) for y in years]
        x = np.array(years); y = np.array(series, dtype=float)
        a, b = np.polyfit(x, y, 1)
        job_trends[job] = {"series": series, "total": int(y.sum()),
                           "slope": float(a),
                           "trend_score": float(a / (y.mean() + 1e-8))}
    out = {"years": years, "skill_trends": trends, "job_trends": job_trends,
           "top_rising_skills": [k for k, _ in up[:10]],
           "top_rising_jobs": [k for k, v in
                               sorted(job_trends.items(), key=lambda kv: -kv[1]["trend_score"])[:10]]}
    with open(TREND_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log(f"\n[4.2] 趋势分析 -> {TREND_JSON}")
    log(f"[4.3] 上升Top5技能: {out['top_rising_skills'][:5]}")
    log(f"[4.4] 上升Top5岗位: {out['top_rising_jobs'][:5]}")
    return out


def stage5_predict_2026(df, entities, trend_out):
    log("\n" + "=" * 70)
    log(f"Stage 5: {TARGET_YEAR} 年外推预测")
    log("=" * 70)
    years = trend_out["years"]
    skill_trends = trend_out["skill_trends"]
    job_trends = trend_out["job_trends"]
    target_skill = "大模型微调"
    target_job = "大模型算法工程师"
    log(f"[5.1] 目标技能 = {target_skill}")
    log(f"[5.2] 目标岗位 = {target_job}")

    sk_info = skill_trends.get(target_skill)
    if sk_info is None:
        log(f"  [警告] 未找到 {target_skill}")
        return None
    a, b = sk_info["slope"], sk_info["intercept"]
    pred_count = max(0.0, a * TARGET_YEAR + b)
    series = sk_info["series"]

    job_skill_count = {}
    for _, row in df.iterrows():
        if target_skill in str(row["hard_skills"]).split("|"):
            job_skill_count[row["job_title"]] = job_skill_count.get(row["job_title"], 0) + 1
    total_hist = sum(job_skill_count.values()) or 1
    job_pred = []
    for job, c in job_skill_count.items():
        share = c / total_hist
        pred = pred_count * share
        jt = job_trends.get(job, {}).get("trend_score", 0)
        pred_adj = pred * (1 + max(-0.5, min(0.5, jt * 0.3)))
        job_pred.append({"job_title": job, "hist_count": c, "share": round(share, 4),
                         "pred_2026": round(pred, 2), "pred_2026_adj": round(pred_adj, 2),
                         "job_trend": round(jt, 3)})
    job_pred.sort(key=lambda x: -x["pred_2026_adj"])
    log(f"[5.3] {target_skill} 历史: {series}")
    log(f"      拟合: count={a:.3f}*year+{b:.3f}")
    log(f"      2026预测={pred_count:.2f}")
    log(f"[5.4] 2026最需要{target_skill}的岗位:")
    for it in job_pred[:8]:
        log(f"        {it['job_title']}: 历史={it['hist_count']} "
            f"占比={it['share']:.2%} 预测={it['pred_2026_adj']}")

    job_skills = {}
    for _, row in df.iterrows():
        if row["job_title"] == target_job:
            for sk in str(row["hard_skills"]).split("|"):
                if sk:
                    job_skills.setdefault(sk, {}).setdefault(int(row["year"]), 0)
                    job_skills[sk][int(row["year"])] += 1
    job_skill_pred = []
    for sk, yd in job_skills.items():
        s = [yd.get(y, 0) for y in years]
        sa, sb = np.polyfit(np.array(years), np.array(s, dtype=float), 1)
        p26 = max(0.0, sa * TARGET_YEAR + sb)
        job_skill_pred.append({"skill": sk, "series": s, "slope": round(float(sa), 3),
                               "pred_2026": round(float(p26), 2)})
    job_skill_pred.sort(key=lambda x: -x["pred_2026"])
    log(f"[5.5] {target_job} 2026技能需求Top:")
    for it in job_skill_pred[:8]:
        log(f"        {it['skill']}: {it['series']} slope={it['slope']} pred={it['pred_2026']}")

    result = {"target_year": TARGET_YEAR, "target_skill": target_skill,
              "target_job": target_job,
              "skill_A": {"history_series": series, "fit_slope": a,
                          "fit_intercept": b, "pred_2026_count": round(pred_count, 2),
                          "top_jobs_2026": job_pred},
              "skill_B": {"job": target_job, "top_skills_2026": job_skill_pred},
              "method": "线性趋势外推(np.polyfit deg=1)，与 data_gen._TREND 一致："
                        "对年度需求序列拟合 y=a*year+b 外推到 2026；"
                        "岗位排名按历史占比×总量并叠加岗位趋势调整。"}
    with open(PRED_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log(f"\n[5.6] 预测结果 -> {PRED_JSON}")
    return result
