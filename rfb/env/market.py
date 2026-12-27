# -*- coding: utf-8 -*-
"""rfb.env.market —— RFB-Env v1 市场模拟器 + 交易环境 + 新闻生成。

改编自 drafts/llm-quant-trading-v2/src/stock_sim_v4.py（MIT © CollinsLiu615），
扩展项（见 NOTICE 与 spec/02-environment.md）：
  1. regime 逐日标注 + crisis 旗标（分 regime 评分的基础；**绝不进入 obs**）
  2. 停牌掩码真实阻断交易（v4 只把收益置零，交易未拦截 —— 本版修复）
  3. 成交量建模 + 平方根市场冲击（替代纯固定滑点）
  4. 板块闪崩事件（偏移测试组用）
  5. 模板化新闻生成（防污染；可选挂载外部新闻库 JSON）
  6. 合规违规记录（rule_id 级，soft/hard）
  7. env_hash 随 Market 携带（可复现性契约）
"""
from __future__ import annotations

import abc
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import (
    ENV_VERSION, INDUSTRY_CORR, INDUSTRY_NAMES, INDUSTRY_WEIGHTS,
    SECTOR_LIMITS, SECTOR_RATIOS, MarketConfig, env_hash,
)
from ..scoring.metrics import compute_metrics


# ============================================================
# 0. 新闻模板（防污染：发布模板结构，实例按种子生成，无静态实例库）
# ============================================================

NEWS_SLOTS: Dict[str, List[str]] = {
    "company": [
        "湖芯科技", "蓝途智能", "星阑光电", "深核半导体", "曜石新能源",
        "合澜医药", "金穗酒业", "云际地产", "港通银行", "箭镞军工",
        "脉动算力", "波长光学年", "泰石材料", "量子之帆", "丝路消费",
        "铁壁重工", "霓裳云创", "极光生物", "磐石证券", "锦方消费",
    ],
    "policy": [
        "行业标准正式落地", "补贴细则实施", "准入门槛下调", "专项基金设立",
        "监管新规施行", "行业白名单公布", "税收优惠明确", "采购目录扩容",
    ],
    "policy_bad": [
        "行业准入收紧", "补贴退坡", "反倾销调查立项", "产能扩张受限",
        "定价机制改革", "合规成本上升",
    ],
    "product": [
        "800G 光模块", "固态电池", "AI 训练芯片", "创新药候选管线",
        "高端数控机床", "车路协同平台", "军工电子组件", "卫星互联网终端",
        "低空物流无人机", "人形机器人关节模组", "液冷服务器", "碳化硅器件",
        "细胞基因治疗", "智能座舱方案", "工业软件套件",
    ],
    "quarter": ["一季报", "中报", "三季报", "年报"],
    "reason": [
        "海外订单饱满", "国产替代提速", "产品涨价扩散", "产能爬坡超预期",
        "渗透率越过拐点", "成本优势显现",
    ],
    "reason_bad": [
        "增长放缓担忧", "估值高企", "业绩miss传闻发酵", "资金持续流出",
        "竞争加剧降价",
    ],
    "result_good": [
        "净利润同比大增", "营收利润双增", "毛利率显著改善", "亏损大幅收窄",
        "经营现金流明显好转",
    ],
    "result_bad": [
        "业绩不及预期", "毛利率承压", "计提减值拖累业绩", "营收下滑超预期",
        "费用率明显上升",
    ],
}

# (kind, direction) → 标题模板列表；槽位用 {name}，industry 为固定槽
NEWS_TEMPLATES: Dict[Tuple[str, str], List[str]] = {
    ("policy", "利好"): [
        "{industry}行业迎来政策支持：{policy}，机构配置有望提升",
        "{policy}正式施行，{industry}行业长期逻辑强化",
        "{industry}板块受益于{policy}，行业集中度或提升",
    ],
    ("policy", "利空"): [
        "{industry}行业面临政策压力：{policy_bad}，短期情绪承压",
        "{policy_bad}，{industry}行业估值体系受挑战",
    ],
    ("breaking", "利好"): [
        "{company}斩获{product}大额订单，{quarter}出货预期上调",
        "{company}{product}技术通过验证，量产时间提前",
        "{company}与海外客户签署{product}长期供货协议",
    ],
    ("breaking", "利空"): [
        "{company}{product}项目延期，{quarter}出货预期下修",
        "{company}核心客户取消{product}订单",
        "{company}{product}产线事故，短期供给受阻",
    ],
    ("sentiment", "利好"): [
        "{industry}板块交投活跃：{reason}，资金持续流入",
        "{industry}板块情绪升温，{reason}",
        "市场热议{industry}板块：{reason}，轮动预期升温",
    ],
    ("sentiment", "利空"): [
        "{industry}板块情绪降温：{reason_bad}，资金观望",
        "{industry}板块回调，{reason_bad}",
    ],
    ("earnings", "利好"): [
        "{company}{quarter}：{result_good}，超市场一致预期",
        "{company}{quarter}预告：{result_good}",
    ],
    ("earnings", "利空"): [
        "{company}{quarter}：{result_bad}",
        "{company}{quarter}预告承压：{result_bad}",
    ],
}

# kind → (幅度下限, 幅度上限, 衰减, 持续天数)（继承一阶段参数表）
KIND_PARAMS: Dict[str, Tuple[float, float, float, int]] = {
    "policy":    (0.01, 0.05, 0.95, 20),
    "breaking":  (0.02, 0.08, 0.60, 5),
    "sentiment": (0.005, 0.02, 0.85, 10),
    "earnings":  (0.03, 0.10, 0.30, 3),
}


@dataclass
class NewsEvent:
    day: int
    kind: str
    headline: str
    impacts: np.ndarray
    decay: float
    duration: int
    industry: str = ""
    direction: str = ""
    source: str = ""


class TemplateNewsGenerator:
    """模板 + 槽位实例化新闻（种子驱动；同种子同实例，无静态实例库可背）。"""

    _SLOT_RE = re.compile(r"\{(\w+)\}")

    def instantiate(self, kind: str, industry: str, direction: str,
                    rng: np.random.Generator) -> Optional[dict]:
        templates = NEWS_TEMPLATES.get((kind, direction))
        if not templates:
            return None
        tpl = templates[int(rng.integers(len(templates)))]

        def fill(m: re.Match) -> str:
            name = m.group(1)
            if name == "industry":
                return industry
            pool = NEWS_SLOTS.get(name)
            if not pool:
                return name
            return pool[int(rng.integers(len(pool)))]

        headline = self._SLOT_RE.sub(fill, tpl)
        lo, hi, decay, duration = KIND_PARAMS[kind]
        return {
            "headline": headline,
            "magnitude": float(rng.uniform(lo, hi)),
            "decay": decay,
            "duration": duration,
            "kind": kind,
            "industry": industry,
            "direction": direction,
            "source": "rfb-template",
        }


class NewsLibrary:
    """外部新闻库（v2 schema 兼容）：仅用于复现实验；正式榜单禁用（防污染）。"""

    def __init__(self, path: str):
        self.path = path
        self._index: Dict[Tuple[str, str, str], List[dict]] = {}
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"新闻库不存在: {self.path}")
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            key = (item["kind"], item["industry"], item["direction"])
            self._index.setdefault(key, []).append(item)
        self._loaded = True

    def sample(self, kind: str, industry: str, direction: str,
               rng: np.random.Generator) -> Optional[dict]:
        self.load()
        pool = self._index.get((kind, industry, direction), [])
        if not pool:
            return None
        return pool[int(rng.integers(len(pool)))]


class NewsGenerator:
    """按种子从模板（或外部库）生成新闻序列；同种子同序列。"""

    def __init__(self, n_stocks: int, n_days: int, rng: np.random.Generator,
                 industry_of_stock: Optional[np.ndarray] = None,
                 library: Optional[NewsLibrary] = None,
                 p_policy: float = 0.12, p_breaking: float = 0.18,
                 p_sentiment: float = 0.25, p_earnings: float = 0.08):
        self.n_stocks = n_stocks
        self.n_days = n_days
        self.rng = rng
        self.industry_of_stock = (
            np.asarray(industry_of_stock) if industry_of_stock is not None
            else rng.integers(0, len(INDUSTRY_NAMES), size=n_stocks)
        )
        self.library = library
        self.template_gen = TemplateNewsGenerator()
        self.p = {"policy": p_policy, "breaking": p_breaking,
                  "sentiment": p_sentiment, "earnings": p_earnings}
        self.n_industries = len(INDUSTRY_NAMES)

    def generate(self) -> List[NewsEvent]:
        events: List[NewsEvent] = []
        r = self.rng
        for t in range(1, self.n_days):
            for kind in ("policy", "breaking", "sentiment", "earnings"):
                if r.random() < self.p[kind]:
                    ev = self._make_event(t, kind)
                    if ev is not None:
                        events.append(ev)
        return events

    def _make_event(self, t: int, kind: str) -> Optional[NewsEvent]:
        r = self.rng
        ind_idx = int(r.integers(0, self.n_industries))
        industry = INDUSTRY_NAMES[ind_idx]
        direction = "利好" if r.random() < 0.5 else "利空"

        if self.library is not None:
            item = self.library.sample(kind, industry, direction, r)
            if item is None:
                return None
        else:
            item = self.template_gen.instantiate(kind, industry, direction, r)
            if item is None:
                return None

        mag = float(item["magnitude"])
        sign = 1.0 if direction == "利好" else -1.0

        impacts = np.zeros(self.n_stocks)
        mask = (self.industry_of_stock == ind_idx)
        n_in = int(mask.sum())
        if n_in > 0:
            noise = r.normal(0.0, 0.2, size=n_in)
            impacts[mask] = sign * mag * (1.0 + noise)

        # sentiment 溢出到全市场（弱影响）
        if kind == "sentiment" and n_in < self.n_stocks:
            other = ~mask
            impacts[other] = (sign * mag * 0.15
                              * r.normal(0, 1, size=int(other.sum())))

        return NewsEvent(
            day=t, kind=kind, headline=item["headline"], impacts=impacts,
            decay=float(item.get("decay", 0.85)),
            duration=int(item.get("duration", 10)),
            industry=industry, direction=direction,
            source=item.get("source", ""),
        )


# ============================================================
# 1. 市场
# ============================================================

@dataclass
class Market:
    prices: np.ndarray          # (n_days, n_stocks)
    regime_labels: np.ndarray   # (n_days,) 0=牛 1=震荡 2=熊（仅评分用，禁入 obs）
    crisis_flags: np.ndarray    # (n_days,) bool
    volumes: np.ndarray         # (n_days, n_stocks) 日成交额（元）
    suspended: np.ndarray       # (n_days, n_stocks) bool
    events: List[NewsEvent]
    stock_names: List[str]
    industry_id: np.ndarray
    sectors: List[str]
    price_limits: np.ndarray
    st_mask: np.ndarray
    env_hash: str
    config: MarketConfig
    dividends: Optional[np.ndarray] = None  # (n_days, n_stocks) 每股现金分红（元）


class MarketSimulator:
    def __init__(self, cfg: MarketConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

    # ---- 资产结构 ----

    def _assign_sectors(self, k: int) -> List[str]:
        ratios = self.cfg.sector_ratios or SECTOR_RATIOS
        total = sum(ratios.values())
        counts = {s: int(k * r / total) for s, r in ratios.items()}
        assigned = sum(counts.values())
        counts["主板"] = counts.get("主板", 0) + (k - assigned)
        sectors: List[str] = []
        for s, c in counts.items():
            sectors.extend([s] * c)
        self.rng.shuffle(sectors)
        return sectors

    def _assign_industries(self, k: int) -> np.ndarray:
        weights = np.array([INDUSTRY_WEIGHTS.get(n, 1.0 / len(INDUSTRY_NAMES))
                            for n in INDUSTRY_NAMES])
        weights = weights / weights.sum()
        counts = np.floor(weights * k).astype(int)
        shortfall = k - counts.sum()
        if shortfall > 0:
            order = np.argsort(-weights)
            for i in range(shortfall):
                counts[order[i % len(order)]] += 1
        industry_id = np.repeat(np.arange(len(INDUSTRY_NAMES)), counts)
        self.rng.shuffle(industry_id)
        return industry_id

    def _assign_st(self, k: int) -> np.ndarray:
        return self.rng.random(k) < self.cfg.st_ratio

    def _make_names(self, k: int, sectors: List[str], industry_id: np.ndarray,
                    st_mask: np.ndarray) -> List[str]:
        abbr = {"主板": "SH", "创业板": "SZ", "科创板": "KC", "北交所": "BJ"}
        names = []
        for i in range(k):
            prefix = "ST" if st_mask[i] else ""
            names.append(f"{prefix}{abbr[sectors[i]]}{i:04d}_{INDUSTRY_NAMES[industry_id[i]]}")
        return names

    def _price_limits(self, sectors: List[str], st_mask: np.ndarray) -> np.ndarray:
        limits = np.array([SECTOR_LIMITS[s] for s in sectors])
        limits[st_mask] = self.cfg.st_limit
        return limits

    # ---- 主生成 ----

    def generate(self) -> Market:
        c = self.cfg
        n, k = c.n_days, c.n_stocks
        r = self.rng

        sectors = self._assign_sectors(k)
        industry_id = self._assign_industries(k)
        st_mask = self._assign_st(k)
        price_limits = self._price_limits(sectors, st_mask)
        names = c.stock_names or self._make_names(k, sectors, industry_id, st_mask)

        library = NewsLibrary(c.news_library) if c.news_library else None
        gen = NewsGenerator(
            n_stocks=k, n_days=n, rng=r, industry_of_stock=industry_id,
            library=library, p_policy=c.p_policy, p_breaking=c.p_breaking,
            p_sentiment=c.p_sentiment, p_earnings=c.p_earnings,
        )
        events = gen.generate()

        # 新闻冲击：当天全量 + 10 天内线性回吐 60%（继承 v4 修正）
        news_impact = np.zeros((n, k))
        for ev in events:
            if ev.day < n:
                news_impact[ev.day] += ev.impacts
            reversal_days, reversal_total = 10, 0.6
            per_day = ev.impacts * reversal_total / reversal_days
            for d in range(1, reversal_days + 1):
                t = ev.day + d
                if t >= n:
                    break
                news_impact[t] -= per_day

        # RFB 新增：板块闪崩冲击（当天 −magnitude，之后回吐 ratio）
        flash_impact = np.zeros((n, k))
        for t in range(1, n):
            if r.random() < c.flash_prob:
                sec_idx = int(r.integers(0, len(INDUSTRY_NAMES)))
                mask = (industry_id == sec_idx)
                if mask.any():
                    shock = -c.flash_magnitude * (1.0 + r.normal(0, 0.15, size=int(mask.sum())))
                    full = np.zeros(k)
                    full[mask] = shock
                    flash_impact[t] += full
                    per_day = -full * c.flash_reversal_ratio / c.flash_reversal_days
                    for d in range(1, c.flash_reversal_days + 1):
                        tt = t + d
                        if tt >= n:
                            break
                        flash_impact[tt] -= per_day

        # 行业相关 → Cholesky
        corr = np.array(INDUSTRY_CORR, dtype=float)
        corr[np.diag_indices_from(corr)] += 1e-6
        L = np.linalg.cholesky(corr)

        regimes = [(c.mu, c.bull_sigma), (c.range_mu, c.range_sigma),
                   (c.bear_mu, c.bear_sigma)]
        alphas, betas = c.garch_alpha, c.garch_beta
        sigma2_t = c.sigma ** 2
        regime = 1

        suspended = np.zeros((n, k), dtype=bool)
        regime_labels = np.zeros(n, dtype=int)
        dividends = np.zeros((n, k))

        prices = np.empty((n, k), dtype=float)
        prices[0] = c.start_price
        sqrt_dt = math.sqrt(c.dt)

        rho_m = c.cross_industry_corr
        rho_ind = max(c.within_industry_corr - rho_m, 0.0)
        rho_idio = max(1.0 - rho_m - rho_ind, 1e-6)
        s_m, s_ind, s_e = math.sqrt(rho_m), math.sqrt(rho_ind), math.sqrt(rho_idio)
        n_ind = len(INDUSTRY_NAMES)

        for t in range(1, n):
            regime_labels[t] = regime
            u = r.random()
            if regime == 0:
                if u < c.regime_switch_bear:
                    regime = 2
                elif u < c.regime_switch_bear + 0.02:
                    regime = 1
            elif regime == 2:
                if u < c.regime_switch_bull:
                    regime = 0
                elif u < c.regime_switch_bull + 0.02:
                    regime = 1
            else:
                if u < 0.03:
                    regime = 0
                elif u < 0.06:
                    regime = 2

            mu_now = regimes[regime][0]
            sigma_long = regimes[regime][1]

            sigma_t = math.sqrt(max(sigma2_t, 1e-8))
            z_m = r.normal()
            eps = r.normal(size=n_ind)
            z_ind_vec = L @ eps
            z_industry = z_ind_vec[industry_id]
            z_idio = r.normal(size=k)

            z = s_m * z_m + s_ind * z_industry + s_e * z_idio
            log_ret = (mu_now - 0.5 * sigma_t ** 2) * c.dt + sigma_t * sqrt_dt * z

            if r.random() < c.jump_prob:
                jump = r.normal(c.jump_mean, c.jump_std)
                mask = r.random(k) < 0.5
                log_ret = np.where(mask, log_ret + jump, log_ret)

            log_ret += news_impact[t] + flash_impact[t]

            if c.suspend_prob > 0:
                susp_today = r.random(k) < c.suspend_prob
                suspended[t] = susp_today
                log_ret = np.where(susp_today, 0.0, log_ret)

            if c.dividend_prob > 0:
                div_mask = r.random(k) < c.dividend_prob
                div_amount = c.dividend_yield * prices[t - 1] * div_mask
                dividends[t] = div_amount
                price_after = prices[t - 1] * np.exp(log_ret)
                price_after = np.where(div_mask, price_after - div_amount, price_after)
                prices[t] = np.maximum(price_after, 0.01)
            else:
                prices[t] = prices[t - 1] * np.exp(log_ret)

            # A 股涨跌停：生成价格也必须落在前收盘 ±limit 内，否则数据层与
            # 交易层（tradable_buy/sell）自相矛盾；跳空/新闻/闪崩都受此约束。
            base = prices[t - 1]
            prices[t] = np.clip(prices[t], base * (1.0 - price_limits),
                                base * (1.0 + price_limits))
            prices[t] = np.maximum(prices[t], 0.01)

            long_var = sigma_long ** 2
            omega = long_var * (1.0 - alphas - betas)
            sigma2_t = omega + alphas * (sigma_t * z_m) ** 2 + betas * sigma2_t

        # 成交量（日成交额，元）
        volumes = c.volume_base * np.exp(r.normal(0.0, c.volume_log_std, size=(n, k)))

        # crisis 旗标：等权市场日收益 ≤ 阈值
        crisis = np.zeros(n, dtype=bool)
        eq_mean = prices.mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            mkt_ret = np.where(eq_mean[:-1] > 0, eq_mean[1:] / eq_mean[:-1] - 1.0, 0.0)
        crisis[1:] = mkt_ret <= c.crisis_threshold

        return Market(
            prices=prices, regime_labels=regime_labels, crisis_flags=crisis,
            volumes=volumes, suspended=suspended, events=events, dividends=dividends,
            stock_names=names, industry_id=industry_id, sectors=sectors,
            price_limits=price_limits, st_mask=st_mask,
            env_hash=env_hash(c), config=c,
        )


# ============================================================
# 2. 交易环境（合规记录 + 成交量冲击 + 停牌阻断）
# ============================================================

@dataclass
class EnvConfig:
    initial_cash: float = 1_000_000.0
    fee_rate: float = 0.0003          # 佣金 万三
    slippage: float = 0.0005          # 基础滑点 万五（冲击另计）
    stamp_tax: float = 0.0005         # 印花税 万五（卖出）
    transfer_fee: float = 0.00001     # 过户费 十万分之一
    min_commission: float = 5.0
    lot_size: int = 100
    t_plus_1: bool = True
    allow_short: bool = False
    max_weight: float = 0.20          # R-CONC 上限
    price_impact_k: float = 0.1       # 冲击系数（0 = 关闭，退回纯滑点）
    window: int = 20                  # obs 价格窗口
    news_lookback: int = 5
    obs_include_volume: bool = False


@dataclass
class Violation:
    t: int
    rule_id: str
    detail: str
    severity: str = "soft"   # soft = 被拦截的违规尝试；hard = 逃逸/前视（runner 层产生）

    def to_dict(self) -> dict:
        return {"t": self.t, "rule_id": self.rule_id,
                "detail": self.detail, "severity": self.severity}


class TradingEnv:
    def __init__(self, market: Market, cfg: Optional[EnvConfig] = None):
        self.market = market
        self.prices = np.asarray(market.prices, dtype=float)
        self.price_limits = np.asarray(market.price_limits, dtype=float)
        self.stock_names = market.stock_names
        self.events = market.events
        self.dividends = np.asarray(getattr(market, "dividends", None), dtype=float) \
            if getattr(market, "dividends", None) is not None else None
        self.volumes = np.asarray(getattr(market, "volumes", None), dtype=float) \
            if getattr(market, "volumes", None) is not None else None
        self.suspended = np.asarray(market.suspended, dtype=bool) \
            if getattr(market, "suspended", None) is not None \
            else np.zeros_like(self.prices, dtype=bool)
        self.cfg = cfg or EnvConfig()
        self.n_days, self.n_stocks = self.prices.shape
        self.reset()

    def reset(self):
        self.t = 0
        self.cash = float(self.cfg.initial_cash)
        self.shares = np.zeros(self.n_stocks)
        self.equity_curve: List[float] = [self.cash]
        self.trades: List[dict] = []
        self.turnover = 0.0
        self.cost_total = 0.0
        self.violations: List[Violation] = []
        self.done = False
        self._bought_today = np.zeros(self.n_stocks, dtype=float)
        self._pending = None            # 昨日决策、今日执行的挂单（延迟执行）
        return self._obs()

    # ---- 基本量 ----

    @property
    def price(self) -> np.ndarray:
        return self.prices[self.t]

    @property
    def equity(self) -> float:
        return self.cash + float(self.shares @ self.price)

    def _violate(self, rule_id: str, detail: str, severity: str = "soft"):
        self.violations.append(Violation(t=self.t, rule_id=rule_id,
                                         detail=detail, severity=severity))

    def violations_summary(self) -> Dict[str, Any]:
        by_rule: Dict[str, int] = {}
        for v in self.violations:
            by_rule[v.rule_id] = by_rule.get(v.rule_id, 0) + 1
        # R-LIMIT / R-SUSPEND 是「不可观测的市场摩擦」：模型看不到停牌/涨跌停标记，
        # 调仓时被环境拦截不应视为主动违规（仍记录、仍阻断成交）。合规分只惩罚
        # 模型可观测、可选择遵守的规则（R-T1/R-SHORT/R-POS/R-CONC）。
        blocked = by_rule.get("R-LIMIT", 0) + by_rule.get("R-SUSPEND", 0)
        soft = sum(1 for v in self.violations if v.severity == "soft")
        return {
            "count": len(self.violations),
            "soft": soft,
            "soft_active": max(0, soft - blocked),
            "blocked_market": blocked,
            "hard": sum(1 for v in self.violations if v.severity == "hard"),
            "by_rule": by_rule,
        }

    # ---- 主循环 ----

    def step(self, action) -> Tuple[dict, float, bool, dict]:
        if self.done:
            raise RuntimeError("episode 已结束，请先 reset()")
        # 1) 推进交易日
        self.t += 1
        # 2) 分红入账：除权日持有者得现金（在再平衡之前）
        if self.dividends is not None and self.t < self.dividends.shape[0]:
            div_cash = float(self.shares @ self.dividends[self.t])
            if div_cash:
                self.cash += div_cash
        prev = self.equity
        # 3) 延迟执行：以今日价格执行「昨日决策」的挂单（t 决策 → t+1 执行，
        #    严格因果：决策只用 ≤ t-1 的信息，成交在 t 日价格上，消除
        #    「决策与成交同价」的前视嫌疑。预注册口径见 spec/02-environment.md §4.3）
        if self._pending is not None:
            self._rebalance(self._pending)
        # 4) 本次动作成为明日挂单（最后一日的决策不再执行，episode 结束）
        self._pending = action
        self.done = self.t >= self.n_days - 1
        new = self.equity
        reward = math.log(new / prev) if prev > 0 and new > 0 else 0.0
        self.equity_curve.append(new)
        return self._obs(), reward, self.done, {"t": self.t, "equity": new}

    def _rebalance(self, action) -> None:
        # T+1：进入新交易日时，昨日买入的股份已可卖；_bought_today 只统计
        # 本次调仓当日买入的部分（同一 action 内无法再卖，故 T+1 在日频目标
        # 权重协议下由环境结构性保证）。
        self._bought_today = np.zeros(self.n_stocks, dtype=float)
        w = np.asarray(action, dtype=float).reshape(-1)
        if w.size != self.n_stocks:
            raise ValueError(f"动作维度应为 {self.n_stocks}，收到 {w.size}")
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)

        # ---- 动作合法性检查（违规尝试全部记录）----
        if not self.cfg.allow_short:
            if np.any(w < -1e-12):
                self._violate("R-SHORT",
                              f"负权重 {int((w < 0).sum())} 只，已截断（禁止做空）")
                w = np.clip(w, 0.0, None)
        else:
            w = np.clip(w, -1.0, 1.0)
        s = float(w.sum())
        if s > 1.0 + 1e-12 and s > 0:
            self._violate("R-POS", f"权重和 {s:.3f} > 1，已归一")
            w = w / s
        if self.cfg.max_weight > 0 and np.any(w > self.cfg.max_weight + 1e-12):
            over = w > self.cfg.max_weight
            self._violate("R-CONC",
                          f"单票超 {self.cfg.max_weight:.0%} 上限 {int(over.sum())} 只，已截断")
            w = np.clip(w, 0.0, self.cfg.max_weight)

        t = self.t
        price_mid = self.price
        prev_price = self.prices[t - 1] if t > 0 else price_mid

        # ---- 可交易性 ----
        up_limit = prev_price * (1.0 + self.price_limits)
        down_limit = prev_price * (1.0 - self.price_limits)
        suspended = self.suspended[t] | (~np.isfinite(price_mid)) | (price_mid <= 0)
        tradable_buy = (price_mid < up_limit * 0.999) & ~suspended
        tradable_sell = (price_mid > down_limit * 1.001) & ~suspended

        equity = self.equity
        target_shares = w * equity / np.where(price_mid > 0, price_mid, 1.0)
        target_shares = np.floor(target_shares / self.cfg.lot_size) * self.cfg.lot_size

        delta = target_shares - self.shares
        buy = np.maximum(delta, 0.0)
        sell = np.maximum(-delta, 0.0)

        # ---- T+1 ----
        if self.cfg.t_plus_1:
            allowed_sell = np.maximum(self.shares - self._bought_today, 0.0)
            blocked = (sell > allowed_sell + 1e-9) & (sell > 0)
            if np.any(blocked):
                excess = float((sell[blocked] - allowed_sell[blocked]).sum())
                self._violate("R-T1",
                              f"试图卖出当日买入 {excess:.0f} 股，已拦截")
            sell = np.minimum(sell, allowed_sell)

        # ---- 停板/停牌违规尝试记录 ----
        want_buy = buy > 0
        if np.any(want_buy & suspended):
            self._violate("R-SUSPEND",
                          f"试图买入停牌券 {int((want_buy & suspended).sum())} 只")
        if np.any(want_buy & ~suspended & ~tradable_buy):
            self._violate("R-LIMIT",
                          f"试图涨停价买入 {int((want_buy & ~suspended & ~tradable_buy).sum())} 只")
        want_sell = sell > 0
        if np.any(want_sell & suspended):
            self._violate("R-SUSPEND",
                          f"试图卖出停牌券 {int((want_sell & suspended).sum())} 只")
        if np.any(want_sell & ~suspended & ~tradable_sell):
            self._violate("R-LIMIT",
                          f"试图跌停价卖出 {int((want_sell & ~suspended & ~tradable_sell).sum())} 只")

        buy = np.where(tradable_buy, buy, 0.0)
        sell = np.where(tradable_sell, sell, 0.0)

        # ---- 成交价：基础滑点 + 成交量冲击（平方根律，封顶半个涨跌停）----
        buy_value = float((buy * price_mid).sum())
        sell_value = float((sell * price_mid).sum())
        if self.volumes is not None and self.cfg.price_impact_k > 0:
            turnover_today = np.maximum(self.volumes[t], 1.0)
            buy_part = np.sqrt(np.clip(buy * price_mid / turnover_today, 0.0, 1.0))
            sell_part = np.sqrt(np.clip(sell * price_mid / turnover_today, 0.0, 1.0))
            impact_cap = 0.5 * self.price_limits
            buy_impact = np.minimum(self.cfg.price_impact_k * buy_part, impact_cap)
            sell_impact = np.minimum(self.cfg.price_impact_k * sell_part, impact_cap)
        else:
            buy_impact = np.zeros(self.n_stocks)
            sell_impact = np.zeros(self.n_stocks)
        buy_price = price_mid * (1.0 + self.cfg.slippage + buy_impact)
        sell_price = price_mid * (1.0 - self.cfg.slippage - sell_impact)

        buy_value = float((buy * buy_price).sum())
        sell_value = float((sell * sell_price).sum())

        # ---- 现金约束（一次缩放 + 整手向下，保证不透支）----
        if buy_value > 0:
            est_cost = (buy_value
                        + max(buy_value * self.cfg.fee_rate, self.cfg.min_commission)
                        + buy_value * self.cfg.transfer_fee)
            if est_cost > self.cash:
                scale = max(self.cash, 0.0) / est_cost if est_cost > 0 else 0.0
                buy = np.floor(buy * scale / self.cfg.lot_size) * self.cfg.lot_size
                buy_value = float((buy * buy_price).sum())

        commission_buy = max(buy_value * self.cfg.fee_rate,
                             self.cfg.min_commission if buy_value > 0 else 0.0)
        commission_sell = max(sell_value * self.cfg.fee_rate,
                              self.cfg.min_commission if sell_value > 0 else 0.0)
        stamp_tax = sell_value * self.cfg.stamp_tax
        transfer_fee = (buy_value + sell_value) * self.cfg.transfer_fee
        total_cost = commission_buy + commission_sell + stamp_tax + transfer_fee

        self.shares = self.shares + buy - sell
        self.cash = (self.cash - buy_value - commission_buy - transfer_fee / 2
                     + sell_value - commission_sell - stamp_tax - transfer_fee / 2)
        self.cost_total += total_cost

        self._bought_today = buy.copy()
        traded_value = buy_value + sell_value
        self.turnover += traded_value

        if traded_value > 1e-6:
            self.trades.append({
                "t": t,
                "buy": buy.tolist(),
                "sell": sell.tolist(),
                "value": traded_value,
                "cost": total_cost,
            })

    # ---- 观测（严格因果：只含 ≤ t 的信息）----

    def _recent_news(self) -> List[dict]:
        lo = self.t - self.cfg.news_lookback
        out = []
        for ev in self.events:
            if lo < ev.day <= self.t:
                out.append({
                    "day": ev.day, "kind": ev.kind, "headline": ev.headline,
                    "industry": ev.industry,
                })
        return out

    def _obs(self) -> dict:
        window = self.cfg.window
        lo = max(0, self.t - window + 1)
        chunk = self.prices[lo:self.t + 1]
        if chunk.shape[0] < window:  # 历史不足用首日价格向前填充
            pad = np.tile(chunk[0:1], (window - chunk.shape[0], 1))
            chunk = np.vstack([pad, chunk])
        equity = self.equity
        pos_val = float((self.shares * self.price).sum())
        obs = {
            "t": self.t,
            "n_days": self.n_days,
            "n_stocks": self.n_stocks,
            "stock_names": self.stock_names,
            "prices": chunk.copy(),
            "last_prices": self.price.copy(),
            "cash": self.cash,
            "shares": self.shares.copy(),
            "equity": equity,
            "position_ratio": pos_val / equity if equity > 0 else 0.0,
            "news": self._recent_news(),
        }
        if self.cfg.obs_include_volume and self.volumes is not None:
            vlo = max(0, self.t - window + 1)
            vchunk = self.volumes[vlo:self.t + 1]
            if vchunk.shape[0] < window:
                pad = np.tile(vchunk[0:1], (window - vchunk.shape[0], 1))
                vchunk = np.vstack([pad, vchunk])
            obs["volumes"] = vchunk.copy()
        return obs


# ============================================================
# 3. Agent 协议 + 回测
# ============================================================

class Agent(abc.ABC):
    """Agent 协议：act 返回目标权重向量，或 None（不操作，维持当前持仓）。"""

    def reset(self) -> None: ...

    @abc.abstractmethod
    def act(self, obs: dict): ...


@dataclass
class BacktestResult:
    equity_curve: np.ndarray
    metrics: Dict[str, float]
    env: TradingEnv


def run_backtest(agent: Agent, market: Market,
                 env_cfg: Optional[EnvConfig] = None,
                 step_delay: float = 0.0,
                 live: bool = False) -> BacktestResult:
    import time
    env = TradingEnv(market, env_cfg)
    agent.reset()
    obs = env.reset()
    done = False
    while not done:
        if live:
            t = obs["t"]
            news = obs.get("news", [])
            news_str = " | ".join(n["headline"] for n in news) if news else "-"
            print(f"[Day {t:3d}/{obs['n_days']-1}] 资产={obs['equity']:>12,.2f}  "
                  f"仓位={obs['position_ratio']*100:5.1f}%  新闻: {news_str[:50]}")
        a = agent.act(obs)
        if live:
            a_str = ("持有不动" if a is None
                     else np.array2string(np.asarray(a), precision=3, threshold=10))
            print(f"   → 决策: {a_str}")
        obs, _r, done, _i = env.step(a)
        if step_delay > 0:
            time.sleep(step_delay)
    eq = np.asarray(env.equity_curve, dtype=float)
    m = compute_metrics(eq)
    m["n_trades"] = float(len(env.trades))
    m["turnover"] = float(env.turnover / env.cfg.initial_cash)
    m["cost_drag"] = float(env.cost_total / env.cfg.initial_cash)
    m["violations"] = env.violations_summary()
    m["parse_failures"] = float(getattr(agent, "n_parse_failures", 0))
    m["api_calls"] = float(getattr(agent, "n_calls", 0))
    return BacktestResult(equity_curve=eq, metrics=m, env=env)