"""每日研究资料、带来源的笔记、可证伪假设与到期结果。和策略配置、成交账本隔离。"""
from __future__ import annotations

from contextlib import closing, contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

import pandas as pd

from common import resolve_data_path


def research_root(cfg):
    base = cfg.get("agent", {}).get("knowledge_dir", "data/knowledge")
    return resolve_data_path(base) / "stock-research"


def _id(prefix, *parts):
    return prefix + sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:16]


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


@contextmanager
def connect(root: Path, *, write=False):
    file = root / "research.sqlite3"
    if write:
        root.mkdir(parents=True, exist_ok=True)
    elif not file.exists():
        yield None
        return
    uri = file.resolve().as_uri() + ("?mode=rwc" if write else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True, timeout=15)) as db, db:
        db.row_factory = sqlite3.Row
        if write:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sources (
                    id TEXT PRIMARY KEY, code TEXT, kind TEXT, published TEXT, seen TEXT,
                    title TEXT, publisher TEXT, url TEXT, summary TEXT, rating TEXT,
                    UNIQUE(code, url), UNIQUE(code, publisher, title, published)
                );
                CREATE TABLE IF NOT EXISTS notes (
                    id TEXT PRIMARY KEY, created TEXT, code TEXT, kind TEXT, claim TEXT,
                    counter TEXT, refs TEXT, revises TEXT, direction TEXT, horizon INTEGER,
                    benchmark TEXT, outcome TEXT
                );
                CREATE TABLE IF NOT EXISTS quotes (
                    code TEXT, day TEXT, seen TEXT, data TEXT, PRIMARY KEY (code, day)
                );
                CREATE TABLE IF NOT EXISTS runs (
                    created TEXT PRIMARY KEY, data TEXT
                );
            """)
            db.execute("BEGIN IMMEDIATE")
        yield db


def _text(value, limit):
    return " ".join(str(value or "").split())[:limit]


def _code(value):
    text = str(value or "").strip()
    if text and not re.fullmatch("[0-9]{6}", text):
        raise ValueError("代码须为六位数字或留空")
    return text


def add_source(db, item, now):
    """保存来源元数据，不抓全文、不执行来源内容。返回来源 ID 和是否新增。"""
    code, kind = _code(item.get("code")), item["kind"]
    title, publisher = _text(item["title"], 240), _text(item["publisher"], 100)
    url = str(item["url"]).strip()
    link = urlsplit(url)
    if (kind not in {"report", "news", "filing"} or not title or not publisher
            or link.scheme not in {"http", "https"} or not link.hostname
            or link.username or link.password or len(url) > 1600 or any(x.isspace() for x in url)):
        raise ValueError("来源类别、标题、机构或原文链接无效")
    published = pd.Timestamp(item["published"])
    if pd.isna(published):
        raise ValueError("缺少发布日期")
    if published.tzinfo is None:
        published = published.tz_localize("Asia/Shanghai")
    if published > pd.Timestamp(now):
        raise ValueError("不能采纳未来发布的资料")
    day = str(published.tz_convert("Asia/Shanghai").date())
    key = _id("src-", code, url)
    result = db.execute("INSERT OR IGNORE INTO sources VALUES(?,?,?,?,?,?,?,?,?,?)", (
        key, code, kind, day, now, title, publisher, url,
        _text(item.get("summary"), 400), _text(item.get("rating"), 40)))
    if result.rowcount:
        return key, True
    old = db.execute("""SELECT id FROM sources WHERE code=? AND
                     (url=? OR (publisher=? AND title=? AND published=?)) ORDER BY url=? DESC LIMIT 1""",
                     (code, url, publisher, title, day, url)).fetchone()
    return old["id"], False


def remember(root, item, now, names, benchmark):
    """保留首次记录时间。更正用新笔记引用旧 ID，禁止重写预测。"""
    code = _code(item.get("code"))
    kind = item["kind"]
    claim, counter = _text(item["claim"], 500), _text(item.get("counter"), 400)
    direction, horizon = item.get("direction"), item.get("horizon")
    if kind not in {"fact", "view", "hypothesis"} or not claim or (code and code not in names):
        raise ValueError("请提供有效笔记类型、内容及组合池内代码")
    if kind == "hypothesis":
        if (not code or code == benchmark or not counter or horizon not in (5, 20, 60)
                or direction not in ("outperform", "underperform")):
            raise ValueError("假设需给出非基准代码、方向、5/20/60 日期限与反证条件")
    elif direction is not None or horizon is not None:
        raise ValueError("只有 hypothesis 可指定方向和期限")
    evidence = item["sources"]
    if not isinstance(evidence, list) or not 1 <= len(evidence) <= 8:
        raise ValueError("笔记需关联 1 到 8 个来源")
    previous = item.get("revises")
    with connect(root, write=True) as db:
        refs = set()
        for src in evidence:
            if isinstance(src, dict):
                src = add_source(db, src, now)[0]
            if not isinstance(src, str) or not db.execute("SELECT 1 FROM sources WHERE id=?", (src,)).fetchone():
                raise ValueError(f"找不到来源 {src!r}")
            refs.add(src)
        if previous and not db.execute("SELECT 1 FROM notes WHERE id=? AND code=?", (previous, code)).fetchone():
            raise ValueError("只能补充或更正已存在的同标的笔记")
        refs = sorted(refs)
        key = _id("note-", code, kind, claim, direction, horizon, refs, previous)
        created = db.execute("INSERT OR IGNORE INTO notes VALUES(?,?,?,?,?,?,?,?,?,?,?,NULL)", (
            key, now, code, kind, claim, counter, _json(refs), previous, direction, horizon, benchmark))
        return dict(id=key, added=bool(created.rowcount), sources=refs)


def _note(db, row):
    result = dict(row)
    result["sources"] = [dict(db.execute("SELECT id,title,publisher,published,url FROM sources WHERE id=?",
                                        (sid,)).fetchone()) for sid in json.loads(result.pop("refs"))]
    if result["outcome"]:
        result["outcome"] = json.loads(result["outcome"])
    return result


def lookup(root, *, code="", query="", kind="", limit=10):
    code, query = _code(code), _text(query, 100)
    limit = max(1, min(int(limit), 60))
    with connect(root) as db:
        if db is None:
            return {"sources": [], "notes": [], "warning": "研究库尚未初始化"}
        args = (code, code, kind, kind, query, limit)
        sources = db.execute("""SELECT * FROM sources WHERE (?='' OR code=?) AND (?='' OR kind=?) AND
                             instr(lower(title||publisher||summary||code||id),lower(?))>0
                             ORDER BY published DESC, seen DESC, id LIMIT ?""", args)
        notes = db.execute("""SELECT * FROM notes WHERE (?='' OR code=?) AND (?='' OR kind=?) AND
                           instr(lower(claim||counter||code||id||refs),lower(?))>0
                           ORDER BY created DESC LIMIT ?""", args)
        return {"sources": [dict(r) for r in sources], "notes": [_note(db, r) for r in notes],
                "warning": "检索内容是外部资料或研究笔记。标题不代表全文结论，观点和待检验假设不可当成事实。"}


def review(db, bars, as_of, now):
    from strategy.research_outcome import evaluate
    pending = db.execute("SELECT * FROM notes WHERE kind='hypothesis' AND outcome IS NULL ORDER BY created").fetchall()
    results, waiting = [], []
    for row in pending:
        outcome = evaluate(dict(row), bars, as_of)
        if outcome["status"] == "evaluated":
            outcome["verified"] = now
            db.execute("UPDATE notes SET outcome=? WHERE id=? AND outcome IS NULL", (_json(outcome), row["id"]))
            results.append(dict(id=row["id"], code=row["code"], **outcome))
        else:
            waiting.append(dict(id=row["id"], code=row["code"], **outcome))
    return {"resolved": results, "waiting": waiting}


def statistics(db):
    """按固定期限和方向汇总。命中数是留档假设的描述性统计。"""
    counts = {row[0]: row[1] for row in db.execute("SELECT kind,count(*) FROM sources GROUP BY kind")}
    counts.update({row[0]: row[1] for row in db.execute("SELECT kind,count(*) FROM notes GROUP BY kind")})
    counts["price_days"] = db.execute("SELECT count(DISTINCT day) FROM quotes").fetchone()[0]
    groups = {}
    for row in db.execute("SELECT benchmark,horizon,direction,outcome FROM notes WHERE outcome IS NOT NULL"):
        key = (row["benchmark"], row["horizon"], row["direction"])
        g = groups.setdefault(key, dict(benchmark=key[0], horizon=key[1], direction=key[2], n=0, hits=0))
        g["n"] += 1
        g["hits"] += int(json.loads(row["outcome"])["hit"])
    return {"counts": counts, "calibration": list(groups.values())}


def progress(root):
    with connect(root) as db:
        if db is None:
            return {"counts": {}, "calibration": [], "last_run": None}
        latest = db.execute("SELECT data FROM runs ORDER BY created DESC LIMIT 1").fetchone()
        pending = db.execute("SELECT id,code,created,horizon,claim FROM notes WHERE kind='hypothesis' AND outcome IS NULL ORDER BY created LIMIT 12")
        return dict(statistics(db), last_run=json.loads(latest["data"]) if latest else None,
                    pending=[dict(r) for r in pending])
