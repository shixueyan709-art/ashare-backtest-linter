#!/usr/bin/env python3
"""A-share backtest linter with CLI, HTML report, and local web UI."""

from __future__ import annotations

import argparse
import ast
import html
import json
import re
import sys
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse


@dataclass
class Finding:
    severity: str
    message: str
    line: int | None = None
    evidence: str | None = None


@dataclass
class CheckResult:
    key: str
    title: str
    status: str
    score: int
    summary: str
    recommendation: str
    findings: list[Finding]

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "title": self.title,
            "status": self.status,
            "score": self.score,
            "summary": self.summary,
            "recommendation": self.recommendation,
            "findings": [
                {
                    "severity": item.severity,
                    "message": item.message,
                    "line": item.line,
                    "evidence": item.evidence,
                }
                for item in self.findings
            ],
        }


@dataclass
class AnalysisResult:
    source: str
    checks: list[CheckResult]
    syntax_error: str | None = None

    @property
    def score(self) -> int:
        if not self.checks:
            return 0
        return round(sum(item.score for item in self.checks) / len(self.checks))

    @property
    def risk(self) -> str:
        if self.score >= 85:
            return "低风险"
        if self.score >= 65:
            return "中风险"
        return "高风险"

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "risk": self.risk,
            "syntax_error": self.syntax_error,
            "checks": [item.to_dict() for item in self.checks],
        }


def _lines(source: str) -> list[str]:
    return source.splitlines()


def _line_evidence(source: str, line: int | None) -> str | None:
    if line is None:
        return None
    lines = _lines(source)
    if 1 <= line <= len(lines):
        return lines[line - 1].strip()
    return None


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id.lower()
    if isinstance(node, ast.Attribute):
        return node.attr.lower()
    return ""


def _contains_any(source: str, terms: tuple[str, ...]) -> bool:
    lowered = source.lower()
    return any(term.lower() in lowered for term in terms)


def _has_trading_logic(source: str) -> bool:
    return _contains_any(
        source,
        ("buy(", "sell(", "order(", "place_order", "下单", "买入", "卖出"),
    )


def _check_future(source: str, tree: ast.AST) -> CheckResult:
    issues: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node.func)
        if name == "shift" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
                if isinstance(arg.operand, ast.Constant) and isinstance(
                    arg.operand.value, int
                ):
                    issues.append(
                        Finding(
                            "high",
                            "发现负周期 shift，可能读取未来数据",
                            node.lineno,
                            _line_evidence(source, node.lineno),
                        )
                    )
        if name in {"future", "next", "ahead"}:
            issues.append(
                Finding(
                    "high",
                    "发现可能读取未来值的函数调用",
                    node.lineno,
                    _line_evidence(source, node.lineno),
                )
            )
    if re.search(r"\biloc\s*\[[^\]]*\+\s*[1-9]", source):
        issues.append(Finding("medium", "iloc 索引包含向前偏移"))
    if issues:
        return CheckResult(
            "future",
            "未来函数",
            "fail",
            20,
            "代码中存在明显的未来数据访问模式。",
            "将所有特征与信号限制在当前时点已知的数据；用当前时点的截面或正周期 shift。",
            issues,
        )
    return CheckResult(
        "future",
        "未来函数",
        "pass",
        100,
        "未发现负周期 shift 或向前索引。",
        "仍应在回测引擎中检查数据截断时间和信号执行时点。",
        [],
    )


def _check_overfit(source: str, tree: ast.AST) -> CheckResult:
    search_terms = ("grid_search", "parameter_search", "optimize", "optimization")
    has_search = _contains_any(source, search_terms)
    has_validation = _contains_any(
        source,
        ("walk_forward", "walkforward", "out_of_sample", "validation", "holdout"),
    )
    has_param_loop = any(
        isinstance(node, ast.For)
        and any(
            isinstance(child, ast.Call)
            and _call_name(child.func) in {"range", "product"}
            for child in ast.walk(node)
        )
        for node in ast.walk(tree)
    )
    if has_search or has_param_loop:
        if not has_validation:
            return CheckResult(
                "overfit",
                "过拟合",
                "fail",
                25,
                "存在参数搜索，但未见样本外验证或走前验证。",
                "先划分训练、验证、测试集；使用走前验证，并保留完全未参与调参的数据。",
                [
                    Finding(
                        "high",
                        "参数搜索缺少独立验证设计",
                        next(
                            (
                                node.lineno
                                for node in ast.walk(tree)
                                if isinstance(node, ast.For)
                            ),
                            None,
                        ),
                    )
                ],
            )
        return CheckResult(
            "overfit",
            "过拟合",
            "warn",
            70,
            "存在参数搜索，并看到验证相关代码，但需确认数据划分是否严格。",
            "检查训练、验证、测试集是否按时间隔离，且测试集只使用一次。",
            [],
        )
    return CheckResult(
        "overfit",
        "过拟合",
        "pass",
        100,
        "未发现参数搜索或自动调参逻辑。",
        "若手工调参，也应记录参数组合和样本外表现。",
        [],
    )


def _check_cost(source: str, kind: str) -> CheckResult:
    is_slippage = kind == "slippage"
    title = "滑点" if is_slippage else "手续费"
    terms = (
        ("slippage", "滑点", "spread", "impact")
        if is_slippage
        else ("commission", "手续费", "fee", "tax", "cost")
    )
    has_config = _contains_any(source, terms)
    zero_config = bool(
        re.search(
            r"(slippage|commission|手续费|fee|tax)\s*[:=]\s*"
            r"(0(?:\.0*)?)\s*(?:[#,\n]|$)",
            source,
            re.I,
        )
    )
    if has_config and not zero_config:
        return CheckResult(
            kind,
            title,
            "pass",
            100,
            f"代码中声明了{title}相关配置。",
            f"确认{title}参数是否覆盖真实交易规模和流动性。",
            [],
        )
    if zero_config:
        return CheckResult(
            kind,
            title,
            "fail",
            20,
            f"{title}被设置为 0，回测可能过度乐观。",
            f"为{title}设置合理的非零值，并做敏感性测试。",
            [Finding("high", f"{title}配置为 0")],
        )
    return CheckResult(
        kind,
        title,
        "fail",
        20,
        f"未发现{title}配置。",
        f"在回测引擎中显式设置{title}，不要依赖默认值。",
        [Finding("high", f"缺少{title}配置")],
    )


def _check_survivor(source: str) -> CheckResult:
    has_history = _contains_any(
        source,
        ("delisted", "退市", "suspension", "停牌", "history_universe", "all_stocks"),
    )
    has_universe = _contains_any(
        source, ("stock_list", "universe", "ticker", "symbol", "证券池")
    )
    if has_history:
        return CheckResult(
            "survivor",
            "幸存者偏差",
            "pass",
            100,
            "代码中包含退市、停牌或历史证券池相关处理。",
            "确认历史证券池按日期构建，并保留退市与停牌记录。",
            [],
        )
    if has_universe:
        return CheckResult(
            "survivor",
            "幸存者偏差",
            "warn",
            55,
            "存在证券池逻辑，但未见历史退市或停牌处理。",
            "使用按日期构建的历史全市场证券池，并处理退市、停牌与上市日。",
            [Finding("medium", "证券池可能只包含当前存活股票")],
        )
    return CheckResult(
        "survivor",
        "幸存者偏差",
        "fail",
        20,
        "未发现历史证券池、退市或停牌处理。",
        "改用历史全市场证券池，覆盖退市、停牌、上市日和数据缺失。",
        [Finding("high", "缺少幸存者偏差防护")],
    )


def _check_t1(source: str) -> CheckResult:
    t1_terms = ("t+1", "t_1", "sellable", "can_sell", "available_for_sale", "可卖")
    has_t1 = _contains_any(source, t1_terms)
    has_trade = _has_trading_logic(source)
    if has_t1:
        return CheckResult(
            "t1",
            "T+1 交易",
            "pass",
            100,
            "代码中包含 T+1 或可卖数量相关逻辑。",
            "确认买入当天不能卖出，且跨日可卖数量按实际持仓更新。",
            [],
        )
    if has_trade:
        return CheckResult(
            "t1",
            "T+1 交易",
            "fail",
            20,
            "存在买卖逻辑，但未发现 T+1 可卖约束。",
            "在买入后标记持仓为 T+1，卖出前检查可卖数量与持仓日期。",
            [Finding("high", "缺少 T+1 卖出限制")],
        )
    return CheckResult(
        "t1",
        "T+1 交易",
        "pass",
        100,
        "未发现明确的买卖逻辑，无法判定 T+1 风险。",
        "若策略有交易逻辑，必须显式实现 T+1 可卖约束。",
        [],
    )


def _check_limit(source: str) -> CheckResult:
    limit_terms = (
        "limit_up",
        "limit_down",
        "upper_limit",
        "lower_limit",
        "涨停",
        "跌停",
        "suspend",
        "停牌",
    )
    has_limit = _contains_any(source, limit_terms)
    has_trade = _has_trading_logic(source)
    if has_limit:
        return CheckResult(
            "limit",
            "涨跌停与停牌",
            "pass",
            100,
            "代码中包含涨跌停或停牌相关处理。",
            "确认买入受涨停限制、卖出受跌停限制，停牌期间不成交。",
            [],
        )
    if has_trade:
        return CheckResult(
            "limit",
            "涨跌停与停牌",
            "fail",
            20,
            "存在交易逻辑，但未发现涨跌停或停牌处理。",
            "成交前检查涨停、跌停和停牌状态；不可成交时保持订单或取消。",
            [Finding("high", "缺少涨跌停/停牌约束")],
        )
    return CheckResult(
        "limit",
        "涨跌停与停牌",
        "pass",
        100,
        "未发现明确交易逻辑，无法判定涨跌停风险。",
        "若策略有交易逻辑，必须处理涨跌停和停牌。",
        [],
    )


def _check_plateau(source: str) -> CheckResult:
    has_search = _contains_any(
        source, ("grid_search", "parameter_search", "optimize", "optimization")
    )
    has_plateau = _contains_any(
        source,
        (
            "plateau",
            "sensitivity",
            "robustness",
            "neighbor",
            "邻域",
            "参数高原",
            "敏感性",
        ),
    )
    if has_search and not has_plateau:
        return CheckResult(
            "plateau",
            "参数高原测试",
            "fail",
            25,
            "存在参数搜索，但未见邻域稳健性或参数高原测试。",
            "围绕最优参数测试相邻组合，检查收益是否形成稳定高原而非孤立尖峰。",
            [Finding("high", "缺少参数高原/敏感性分析")],
        )
    if has_search:
        return CheckResult(
            "plateau",
            "参数高原测试",
            "warn",
            70,
            "看到参数高原或敏感性相关代码。",
            "确认测试覆盖最优参数的邻域，并同时观察收益、回撤和交易次数。",
            [],
        )
    return CheckResult(
        "plateau",
        "参数高原测试",
        "pass",
        100,
        "未发现参数搜索，暂不需要参数高原测试。",
        "若进行参数调优，应至少测试最优点周边的参数组合。",
        [],
    )


CHECKS: tuple[Callable[[str, ast.AST], CheckResult], ...] = (
    _check_future,
    _check_overfit,
    lambda source, _: _check_cost(source, "slippage"),
    lambda source, _: _check_cost(source, "commission"),
    lambda source, _: _check_survivor(source),
    lambda source, _: _check_t1(source),
    lambda source, _: _check_limit(source),
    lambda source, _: _check_plateau(source),
)


def analyze(source: str) -> AnalysisResult:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        message = f"第 {exc.lineno or '?'} 行：{exc.msg}"
        return AnalysisResult(source=source, checks=[], syntax_error=message)
    checks = [checker(source, tree) for checker in CHECKS]
    return AnalysisResult(source=source, checks=checks)


def _status_label(status: str) -> str:
    return {"pass": "通过", "warn": "注意", "fail": "风险"}.get(status, status)


def render_html_report(result: AnalysisResult) -> str:
    checks_html = []
    for item in result.checks:
        findings = "".join(
            f"<li><strong>{html.escape(finding.severity.upper())}</strong> "
            f"{html.escape(finding.message)}"
            f"{'（第 %d 行）' % finding.line if finding.line else ''}</li>"
            for finding in item.findings
        )
        if not findings:
            findings = "<li>未发现具体问题。</li>"
        checks_html.append(
            f"""
            <article class="check {item.status}">
              <div class="check-head">
                <span class="badge">{_status_label(item.status)}</span>
                <h2>{html.escape(item.title)}</h2>
                <strong>{item.score}</strong>
              </div>
              <p>{html.escape(item.summary)}</p>
              <ul>{findings}</ul>
              <div class="recommendation">建议：{html.escape(item.recommendation)}</div>
            </article>
            """
        )
    syntax = (
        f'<div class="syntax-error">语法错误：{html.escape(result.syntax_error)}</div>'
        if result.syntax_error
        else ""
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>A 股回测体检报告</title>
  <style>
    :root {{ color-scheme: light; --ink:#172033; --muted:#667085; --bg:#f4f6fa; --card:#fff;
      --pass:#12b76a; --warn:#f79009; --fail:#f04438; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--bg); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif; }}
    main {{ max-width:1100px; margin:auto; padding:48px 24px; }}
    header {{ display:flex; justify-content:space-between; gap:24px; align-items:center; margin-bottom:28px; }}
    h1 {{ margin:0; font-size:32px; }} p {{ line-height:1.65; }}
    .subtitle {{ color:var(--muted); margin-top:8px; }}
    .score {{ position:relative; width:148px; height:148px; border-radius:50%; display:grid; place-items:center;
      background:conic-gradient(#2e90fa calc({result.score} * 1%), #e4e7ec 0); flex:none; }}
    .score::before {{ content:""; width:112px; height:112px; border-radius:50%; background:white; position:absolute; }}
    .score div {{ position:relative; text-align:center; }} .score strong {{ display:block; font-size:38px; }}
    .grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }}
    .check {{ background:var(--card); border:1px solid #e4e7ec; border-radius:16px; padding:22px;
      box-shadow:0 4px 18px rgba(16,24,40,.04); }}
    .check-head {{ display:grid; grid-template-columns:auto 1fr auto; align-items:center; gap:12px; }}
    .check h2 {{ margin:0; font-size:19px; }} .check-head > strong {{ font-size:24px; }}
    .badge {{ border-radius:999px; padding:5px 10px; font-size:12px; color:white; }}
    .pass .badge {{ background:var(--pass); }} .warn .badge {{ background:var(--warn); }}
    .fail .badge {{ background:var(--fail); }}
    ul {{ color:var(--muted); padding-left:18px; }} li {{ margin:8px 0; }}
    .recommendation {{ border-top:1px solid #eaecf0; padding-top:14px; color:#344054; }}
    .syntax-error {{ background:#fee4e2; color:#b42318; padding:16px; border-radius:12px; margin-bottom:20px; }}
    footer {{ color:var(--muted); margin-top:24px; text-align:center; }}
    @media (max-width:760px) {{ header {{ align-items:flex-start; }} .grid {{ grid-template-columns:1fr; }}
      .score {{ width:120px; height:120px; }} .score::before {{ width:90px; height:90px; }} }}
  </style>
</head>
<body><main>
  <header>
    <div><h1>A 股回测体检报告</h1><p class="subtitle">静态扫描结果 · {result.risk} · 仅用于发现可疑模式，不替代真实回测</p></div>
    <div class="score"><div><strong>{result.score}</strong><span>健康分</span></div></div>
  </header>
  {syntax}
  <section class="grid">{''.join(checks_html)}</section>
  <footer>本工具不执行策略代码，报告基于 Python AST 与文本规则生成。</footer>
</main></body></html>"""


WEB_UI = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A 股回测体检工具</title>
<style>
:root{color-scheme:light;--ink:#172033;--muted:#667085;--bg:#f4f6fa;--card:#fff;--brand:#2e90fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif}
main{max-width:1180px;margin:auto;padding:40px 24px}h1{margin:0;font-size:34px}.sub{color:var(--muted);margin:8px 0 24px}
.panel{background:#fff;border:1px solid #e4e7ec;border-radius:16px;padding:20px;margin-bottom:18px}
textarea{width:100%;min-height:340px;border:1px solid #d0d5dd;border-radius:12px;padding:16px;font:14px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;resize:vertical}
.actions{display:flex;gap:12px;align-items:center;margin-top:14px}button{border:0;border-radius:10px;padding:11px 18px;background:var(--brand);color:#fff;font-weight:700;cursor:pointer}
button:disabled{opacity:.6}.hint{color:var(--muted);font-size:13px}
.summary{display:grid;grid-template-columns:180px 1fr;gap:18px;align-items:center}.score{width:150px;height:150px;border-radius:50%;display:grid;place-items:center;background:conic-gradient(var(--brand) var(--p),#e4e7ec 0)}
.score span{width:116px;height:116px;border-radius:50%;background:#fff;display:grid;place-items:center;font-size:34px;font-weight:800}
.result-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.card{border:1px solid #e4e7ec;border-radius:14px;padding:17px;background:#fff}
.card-head{display:flex;justify-content:space-between;gap:10px}.card h3{margin:0;font-size:17px}.status{border-radius:999px;padding:4px 9px;font-size:12px;color:#fff}.pass{background:#12b76a}.warn{background:#f79009}.fail{background:#f04438}
.card p{color:#344054}.card ul{padding-left:18px;color:#667085}.recommend{border-top:1px solid #eaecf0;padding-top:12px;color:#344054}
.error{background:#fee4e2;color:#b42318;padding:14px;border-radius:10px}
@media(max-width:760px){.result-grid{grid-template-columns:1fr}.summary{grid-template-columns:1fr}.score{margin:auto}}
</style>
</head>
<body><main>
<h1>A 股回测“体检工具”</h1><p class="sub">粘贴策略代码，自动扫描未来函数、过拟合、滑点、手续费、幸存者偏差、T+1、涨跌停与参数高原。</p>
<section class="panel"><textarea id="code" placeholder="在这里粘贴 Python 策略代码..."></textarea><div class="actions"><button id="run">开始体检</button><span class="hint">仅进行静态分析，不执行代码</span></div></section>
<section id="report"></section>
</main>
<script>
const labels={pass:"通过",warn:"注意",fail:"风险"};
document.getElementById("run").onclick=async()=>{
 const btn=document.getElementById("run"), report=document.getElementById("report");
 btn.disabled=true;btn.textContent="扫描中...";
 try{
  const response=await fetch("/api/analyze",{method:"POST",headers:{'Content-Type':'application/json'},body:JSON.stringify({code:document.getElementById("code").value})});
  const data=await response.json(); if(!response.ok) throw new Error(data.error||"分析失败");
  if(data.syntax_error){report.innerHTML='<div class="error">语法错误：'+escapeHtml(data.syntax_error)+'</div>';return}
  const cards=data.checks.map(c=>'<article class="card"><div class="card-head"><h3>'+escapeHtml(c.title)+'</h3><span class="status '+c.status+'">'+labels[c.status]+' · '+c.score+'</span></div><p>'+escapeHtml(c.summary)+'</p><ul>'+c.findings.map(f=>'<li>'+escapeHtml(f.message)+(f.line?'（第 '+f.line+' 行）':'')+'</li>').join('')+'</ul><div class="recommend">'+escapeHtml(c.recommendation)+'</div></article>').join('');
  report.innerHTML='<section class="panel summary"><div class="score" style="--p:'+data.score+'%"><span>'+data.score+'</span></div><div><h2>'+data.risk+'</h2><p>八项静态检查已完成。报告仅用于发现可疑模式，不替代真实回测与数据验证。</p></div></section><section class="result-grid">'+cards+'</section>';
 }catch(e){report.innerHTML='<div class="error">'+escapeHtml(e.message)+'</div>'}
 finally{btn.disabled=false;btn.textContent="开始体检"}
};
function escapeHtml(value){return String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "AshareLinter/1.0"

    def do_GET(self) -> None:
        if urlparse(self.path).path != "/":
            self.send_error(404)
            return
        body = WEB_UI.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/analyze":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1_000_000:
                raise ValueError("代码长度不能超过 1 MB")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("请求体必须是 JSON 对象")
            source = payload.get("code")
            if not isinstance(source, str):
                raise ValueError("code 必须是字符串")
            result = analyze(source)
            body = json.dumps(
                result.to_dict(), ensure_ascii=False
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (ValueError, json.JSONDecodeError) as exc:
            body = json.dumps(
                {"error": str(exc)}, ensure_ascii=False
            ).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(
            "%s - - [%s] %s\n"
            % (self.client_address[0], self.log_date_time_string(), format % args)
        )


def _read_source(args: argparse.Namespace) -> str:
    if args.code is not None:
        return args.code
    if args.input:
        return Path(args.input).read_text(encoding="utf-8")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise ValueError("请通过 --code、--input 或标准输入提供策略代码")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="A 股回测策略静态体检工具（不执行策略代码）"
    )
    parser.add_argument("--code", help="直接提供策略代码")
    parser.add_argument("--input", help="读取策略代码文件")
    parser.add_argument("--output", help="输出 HTML 报告路径")
    parser.add_argument("--json", action="store_true", help="输出 JSON 结果")
    parser.add_argument("--serve", action="store_true", help="启动本地网页界面")
    parser.add_argument("--host", default="127.0.0.1", help="网页服务监听地址")
    parser.add_argument("--port", type=int, default=8000, help="网页服务端口")
    args = parser.parse_args(argv)

    if args.serve:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
        print(f"体检工具已启动：http://{args.host}:{args.port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n已停止")
        finally:
            server.server_close()
        return 0

    try:
        source = _read_source(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
        return 2
    result = analyze(source)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0 if not result.syntax_error else 2
    report = render_html_report(result)
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"报告已生成：{args.output}")
    else:
        print(report)
    return 0 if not result.syntax_error else 2


if __name__ == "__main__":
    raise SystemExit(main())
