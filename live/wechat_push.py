"""微信推送(Server酱) —— 组合研究每日建议专用通道。

配置: notify.serverchan.{enable, sendkey_env}
凭证: 先读环境变量, 再读 config/.notify_env (dotenv 风格, 权限 600, 不入库)
限额: 免费版每人每天 5 条, 所以调用方必须按行情日去重。
"""
from __future__ import annotations

import os
from pathlib import Path

import requests

from common import resolve_data_path, setup_logger

log = setup_logger("live.wechat_push")

# 常见返回码: 40001 缺 title, 40008 频率超限, 40013 内容超长
_ERRORS = {40001: "缺少 title", 40002: "缺少 desp 或格式错误",
           40008: "推送频率超限(免费版 5 条/天)", 40013: "内容超长"}


def send_serverchan(sendkey: str, title: str, content: str) -> bool:
    """发到微信服务号。title 上限 32 字, content 为 markdown。"""
    if not sendkey:
        log.warning("Server酱 SendKey 为空, 跳过推送")
        return False
    try:
        resp = requests.post(f"https://sctapi.ftqq.com/{sendkey}.send",
                             data={"title": title[:32], "desp": content}, timeout=15)
        data = resp.json() if resp.content else {}
        if resp.status_code == 200 and data.get("code") == 0:
            log.info(f"Server酱推送成功 ({title})")
            return True
        code = data.get("code")
        # 请求 URL 含 SendKey，错误响应和网络异常可能回显完整 URL。
        reason = _ERRORS.get(code, "服务返回异常")
        log.warning("Server酱推送异常 HTTP %s，%s", resp.status_code, reason)
        return False
    except Exception as e:
        log.error("Server酱推送失败，%s", type(e).__name__)
        return False


def key_from_file(name: str, path: str = "config/.notify_env") -> str:
    """从 dotenv 风格文件取一个键。没有 shell 的调用方(launchd/定时任务)也能用。"""
    p = Path(path)
    if not p.is_absolute():
        p = resolve_data_path(p)
    if not p.is_file():
        return ""
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def notify_wechat(cfg: dict, title: str, content: str) -> bool:
    """入口。未启用或没配 SendKey 时返回 False 并说清缺什么。"""
    sc = (cfg.get("notify") or {}).get("serverchan") or {}
    if not sc.get("enable", False):
        log.info("微信推送未启用 (notify.serverchan.enable=false)")
        return False
    env = sc.get("sendkey_env", "SERVERCHAN_SENDKEY")
    key = os.environ.get(env, "").strip() or key_from_file(env)
    if not key:
        log.warning(f"Server酱 SendKey 未配置: 设置环境变量 {env} 或写入 config/.notify_env")
        return False
    return send_serverchan(key, title, content)
