# file: options_toolkit.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Literal, Tuple, Dict
import math
import numpy as np
import pandas as pd

ModelType = Literal["bs", "black76"]
OptionType = Literal["call", "put"]

# ---------- utilidades estatísticas ----------
SQRT_2PI = math.sqrt(2.0 * math.pi)

def _pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI

def _cdf(x: float) -> float:
    # Aproximação rápida e estável para a CDF Normal (Hastings)
    t = 1.0 / (1.0 + 0.2316419 * abs(x))
    b = [0.319381530, -0.356563782, 1.781477937, -1.821255978, 1.330274429]
    poly = ((((b[4]*t + b[3])*t + b[2])*t + b[1])*t + b[0]) * t
    nd = 1.0 - _pdf(x) * poly
    return nd if x >= 0 else 1.0 - nd

# ---------- núcleo de precificação ----------
def _d1_d2_bs(S, K, r, q, vol, T) -> Tuple[float, float]:
    if vol <= 0 or T <= 0 or S <= 0 or K <= 0:
        return float("nan"), float("nan")
    F = S * math.exp((r - q) * T)
    return _d1_d2_b76(F, K, r, vol, T)

def _d1_d2_b76(F, K, r, vol, T) -> Tuple[float, float]:
    if vol <= 0 or T <= 0 or F <= 0 or K <= 0:
        return float("nan"), float("nan")
    sigma_sqrtT = vol * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * vol * vol * T) / sigma_sqrtT
    d2 = d1 - sigma_sqrtT
    return d1, d2

def price_option(model: ModelType, opt_type: OptionType,
                 S: float, K: float, T: float, r: float,
                 vol: float, q: float = 0.0, F: Optional[float] = None) -> float:
    """
    Preço teórico. 
    - BS: usa S (spot), r, q (div/yield).
    - Black76: usa F (forward) + r; se F=None, calcula F = S*exp((r-q)T).
    """
    if model == "bs":
        d1, d2 = _d1_d2_bs(S, K, r, q, vol, T)
        df_r = math.exp(-r * T)
        df_q = math.exp(-q * T)
        if opt_type == "call":
            return df_q * S * _cdf(d1) - df_r * K * _cdf(d2)
        else:
            return df_r * K * _cdf(-d2) - df_q * S * _cdf(-d1)

    # black76
    F_eff = F if F is not None else S * math.exp((r - q) * T)
    d1, d2 = _d1_d2_b76(F_eff, K, r, vol, T)
    df_r = math.exp(-r * T)
    if opt_type == "call":
        return df_r * (F_eff * _cdf(d1) - K * _cdf(d2))
    else:
        return df_r * (K * _cdf(-d2) - F_eff * _cdf(-d1))

def greeks(model: ModelType, opt_type: OptionType,
           S: float, K: float, T: float, r: float,
           vol: float, q: float = 0.0, F: Optional[float] = None) -> Dict[str, float]:
    """
    Gregas: delta, gamma, vega, theta, rho.
    Convenções:
      - Delta BS: em relação a S.
      - Delta B76: convertido para S via ∂F/∂S = e^{(r-q)T}.
      - Vega em pontos de vol (0.01 = 1pp).
      - Theta: por ano (contínuo).
      - Rho: por ponto percentual de r (1pp).
    """
    if T <= 0 or vol <= 0:
        return {"delta": math.nan, "gamma": math.nan, "vega": math.nan, "theta": math.nan, "rho": math.nan}

    if model == "bs":
        d1, d2 = _d1_d2_bs(S, K, r, q, vol, T)
        df_r = math.exp(-r * T)
        df_q = math.exp(-q * T)
        n_d1 = _pdf(d1)
        # Delta
        if opt_type == "call":
            delta = df_q * _cdf(d1)
        else:
            delta = df_q * (_cdf(d1) - 1.0)
        # Gamma
        gamma = df_q * n_d1 / (S * vol * math.sqrt(T))
        # Vega (por 1pp)
        vega = df_q * S * n_d1 * math.sqrt(T) / 100.0
        # Theta (por ano)
        first = -df_q * S * n_d1 * vol / (2.0 * math.sqrt(T))
        if opt_type == "call":
            theta = first - r * df_r * K * _cdf(d2) + q * df_q * S * _cdf(d1)
        else:
            theta = first + r * df_r * K * _cdf(-d2) - q * df_q * S * _cdf(-d1)
        # Rho (por 1pp)
        if opt_type == "call":
            rho = (T * df_r * K * _cdf(d2)) / 100.0
        else:
            rho = (-T * df_r * K * _cdf(-d2)) / 100.0
        return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}

    # Black-76
    F_eff = F if F is not None else S * math.exp((r - q) * T)
    d1, d2 = _d1_d2_b76(F_eff, K, r, vol, T)
    df_r = math.exp(-r * T)
    n_d1 = _pdf(d1)

    # Delta em relação ao forward
    delta_F = df_r * (_cdf(d1) if opt_type == "call" else (_cdf(d1) - 1.0))
    # Converter para delta em relação a S
    dF_dS = math.exp((r - q) * T)
    delta = delta_F * dF_dS

    # Gamma (aprox., convertendo via (∂F/∂S)^2)
    gamma = df_r * n_d1 / (F_eff * vol * math.sqrt(T)) * (dF_dS ** 2)

    # Vega por 1pp
    vega = (df_r * F_eff * n_d1 * math.sqrt(T)) / 100.0

    # Theta e Rho numéricos robustos
    def _price(tT: float, rr: float) -> float:
        return price_option("black76", opt_type, S, K, tT, rr, vol, q, F_eff if F is not None else None)

    dT = max(1e-6, 1e-4 * T)
    theta = (_price(T + dT, r) - _price(T, r)) / dT  # por ano

    dr = 1e-4  # 1 bp
    rho_abs_per_bp = (_price(T, r + dr) - _price(T, r - dr)) / (2 * dr)  # por 1.0 absoluto
    rho = (rho_abs_per_bp * 0.01)  # por 1pp

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}

# ---------- solver de volatilidade implícita ----------
class ImpliedVolError(Exception):
    pass

def implied_vol(target_price: float, model: ModelType, opt_type: OptionType,
                S: float, K: float, T: float, r: float, q: float = 0.0,
                F: Optional[float] = None, tol: float = 1e-7,
                max_iter: int = 100, vlow: float = 1e-6, vhigh: float = 5.0) -> float:
    """
    Resolve IV com bisseção + Newton (sem SciPy).
    """
    if target_price <= 0:
        raise ImpliedVolError("Preço alvo deve ser > 0.")

    def f(sig):
        return price_option(model, opt_type, S, K, T, r, sig, q, F) - target_price

    # Bisseção para garantir bracketing
    a, b = vlow, vhigh
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        for b_try in [7.5, 10.0]:
            fb = f(b_try)
            if fa * fb <= 0:
                b = b_try
                break
        if fa * fb > 0:
            raise ImpliedVolError("Não foi possível enquadrar a raiz (preço inconsistente com o modelo).")

    x = 0.5 * (a + b)
    for _ in range(max_iter):
        # passo Newton (se vega não for minúscula)
        if model == "bs":
            d1, _ = _d1_d2_bs(S, K, r, q, x, T)
            vega_abs = math.exp(-q * T) * S * _pdf(d1) * math.sqrt(T)
        else:
            F_eff = (S * math.exp((r - q) * T)) if F is None else F
            d1, _ = _d1_d2_b76(F_eff, K, r, x, T)
            vega_abs = math.exp(-r * T) * F_eff * _pdf(d1) * math.sqrt(T)
        fx = f(x)
        if abs(fx) < tol:
            return max(x, vlow)
        if vega_abs > 1e-8:
            x_new = x - fx / vega_abs
            if a < x_new < b and vlow <= x_new <= vhigh:
                x = x_new
                continue
        # fallback bisseção
        if fa * fx < 0:
            b, fb = x, fx
        else:
            a, fa = x, fx
        x = 0.5 * (a + b)
    return x  # melhor esforço

# ---------- modelagem de estruturas ----------
@dataclass
class OptionLeg:
    opt_type: OptionType
    side: Literal["long", "short"]
    qty: float
    K: float
    T: float
    vol: Optional[float] = None
    price_override: Optional[float] = None
    model: ModelType = "bs"
    r: float = 0.0
    q: float = 0.0
    F: Optional[float] = None
    # --------- METADADOS (não afetam o preço) ---------
    commodity_code: Optional[str] = None
    contract_month: Optional[str] = None
    contract_year: Optional[int] = None

    # compat de legado (se algum ponto antigo ainda chamar)
    def _sign(self) -> int:
        return 1 if self.side == "long" else -1

    def premium(self, S: float) -> float:
        """
        Fluxo de caixa do prêmio na data-0 (sinal do mercado):
          - LONG paga -> custo (negativo)
          - SHORT recebe -> crédito (positivo)
        Se não houver vol nem override, retorna 0.0 (não quebra UI).
        """
        cash_sign = -1 if self.side == "long" else 1
        if self.price_override is not None:
            return cash_sign * self.qty * float(self.price_override)
        if self.vol is None:
            return cash_sign * self.qty * 0.0
        p = price_option(self.model, self.opt_type, S, self.K, self.T, self.r, float(self.vol), self.q, self.F)
        return cash_sign * self.qty * p

    def is_priced(self) -> bool:
        return (self.price_override is not None) or (self.vol is not None)

    def greeks(self, S: float) -> Dict[str, float]:
        """
        Gregas da perna (já com sinal e quantidade).
        Se não houver vol, retorna 0.0 para cada grega (ignora na soma agregada).
        """
        if self.vol is None or self.T <= 0:
            return {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}
        g = greeks(self.model, self.opt_type, S, self.K, self.T, self.r, float(self.vol), self.q, self.F)
        sign = 1 if self.side == "long" else -1
        return {k: sign * self.qty * v for k, v in g.items()}

    def payoff_at_expiry(self, S: float) -> float:
        """Payoff na expiração com sinal de posição: long = +, short = -."""
        intrinsic = max(S - self.K, 0.0) if self.opt_type == "call" else max(self.K - S, 0.0)
        pos_sign = 1 if self.side == "long" else -1
        return pos_sign * self.qty * intrinsic


@dataclass
class OptionStructure:
    spot: float
    legs: List[OptionLeg] = field(default_factory=list)

    def add_leg(self, leg: OptionLeg) -> None:
        self.legs.append(leg)

    def remove_leg(self, idx: int) -> None:
        del self.legs[idx]

    def value(self) -> float:
        return sum(leg.premium(self.spot) for leg in self.legs)

    def greeks(self) -> Dict[str, float]:
        if not self.legs:
            return {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}
        agg = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}
        for leg in self.legs:
            g = leg.greeks(self.spot)  # já vem com sinal*qty e tolerante a vol None
            for k in agg:
                agg[k] += g[k]
        return agg

    # ----- cenários e payoff -----
    def scenario_grid(self, pct_down: float = 0.10, pct_up: float = 0.10, n: int = 101) -> pd.DataFrame:
        lo = self.spot * (1 - pct_down)
        hi = self.spot * (1 + pct_up)
        S_grid = np.linspace(lo, hi, n)
        data = {
            "S": S_grid,
            "payoff_expiry_total": np.zeros_like(S_grid),
            "premium_today_total": np.zeros_like(S_grid)
        }
        premium_today = self.value()
        data["premium_today_total"][:] = premium_today

        for i, leg in enumerate(self.legs):
            col = f"payoff_expiry_leg{i}"
            vals = np.array([leg.payoff_at_expiry(s) for s in S_grid])
            data[col] = vals
            data["payoff_expiry_total"] += vals

        df = pd.DataFrame(data)
        df["PnL_expiry_total"] = df["payoff_expiry_total"] + premium_today
        return df

    def legs_table(self) -> pd.DataFrame:
        rows = []
        for i, leg in enumerate(self.legs):
            prem = leg.premium(self.spot)
            # gregas para a tabela: se não houver vol, mostramos NaN (para ficar claro)
            if leg.vol is not None and leg.T > 0:
                g_raw = greeks(leg.model, leg.opt_type, self.spot, leg.K, leg.T, leg.r, float(leg.vol), leg.q, leg.F)
                sign = 1 if leg.side == "long" else -1
                g = {k: sign * leg.qty * v for k, v in g_raw.items()}
            else:
                g = {k: math.nan for k in ["delta", "gamma", "vega", "theta", "rho"]}

            rows.append({
                "idx": i,
                "priced": leg.is_priced(),
                "commodity_code": leg.commodity_code,
                "contract_month": leg.contract_month,
                "contract_year": leg.contract_year,
                "side": leg.side,
                "type": leg.opt_type,
                "qty": leg.qty,
                "K": leg.K,
                "T": leg.T,
                "model": leg.model,
                "r": leg.r,
                "q": leg.q,
                "F": leg.F,
                "vol": leg.vol,
                "premium": prem,   # prêmio já no sinal de mercado (long negativo = custo)
                **g
            })
        return pd.DataFrame(rows)

# ---------- helpers de estruturas conhecidas ----------
def make_call_spread(spot: float, K1: float, K2: float, T: float, vol: float,
                     qty: float = 1.0, r: float = 0.0, q: float = 0.0,
                     model: ModelType = "bs") -> OptionStructure:
    """Long call spread: +Call(K1) -Call(K2)"""
    s = OptionStructure(spot=spot)
    s.add_leg(OptionLeg("call", "long", qty, K1, T, vol=vol, model=model, r=r, q=q))
    s.add_leg(OptionLeg("call", "short", qty, K2, T, vol=vol, model=model, r=r, q=q))
    return s

def make_butterfly(spot: float, K1: float, K2: float, K3: float, T: float, vol: float,
                   qty: float = 1.0, r: float = 0.0, q: float = 0.0,
                   model: ModelType = "bs", kind: OptionType = "call") -> OptionStructure:
    """Butterfly clássica: +1 @K1, -2 @K2, +1 @K3 (call ou put)"""
    s = OptionStructure(spot=spot)
    s.add_leg(OptionLeg(kind, "long", qty, K1, T, vol=vol, model=model, r=r, q=q))
    s.add_leg(OptionLeg(kind, "short", 2*qty, K2, T, vol=vol, model=model, r=r, q=q))
    s.add_leg(OptionLeg(kind, "long", qty, K3, T, vol=vol, model=model, r=r, q=q))
    return s

def make_three_way(spot: float, K_put_sold: float, K_call_sold: float, K_put_bought: float,
                   T: float, vol: float, qty: float = 1.0, r: float = 0.0, q: float = 0.0,
                   model: ModelType = "bs") -> OptionStructure:
    """
    3-way (exemplo): -Put (OTM) + compra proteção put mais baixa + -Call (OTM)
    """
    s = OptionStructure(spot=spot)
    s.add_leg(OptionLeg("put", "short", qty, K_put_sold, T, vol=vol, model=model, r=r, q=q))
    s.add_leg(OptionLeg("put", "long", qty, K_put_bought, T, vol=vol, model=model, r=r, q=q))
    s.add_leg(OptionLeg("call", "short", qty, K_call_sold, T, vol=vol, model=model, r=r, q=q))
    return s
