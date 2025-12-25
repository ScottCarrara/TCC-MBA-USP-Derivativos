from __future__ import annotations
import math
import numpy as np
import pandas as pd
import streamlit as st
from datetime import date, timedelta  # <- adicionamos timedelta

from options_toolkit import (
    price_option, implied_vol, greeks,
    OptionLeg, OptionStructure,
    make_call_spread, make_butterfly, make_three_way
)

# -------------------- CONFIG --------------------
st.set_page_config(
    page_title="Derivativos: Pricer & Estruturas",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -------------------- STATE ---------------------
def init_state():
    if "structure" not in st.session_state:
        st.session_state.structure = OptionStructure(spot=100.0)
    if "filters" not in st.session_state:
        st.session_state.filters = {}
    if "global_meta" not in st.session_state:
        today = date.today()
        st.session_state.global_meta = {
            "commodity_code": "",
            "contract_month": "Z",
            "contract_year": 25,
            "start_date": today,
            "end_date": today + timedelta(days=30),  # default 1 mês
        }

init_state()

MONTH_CODES = ["F","G","H","J","K","M","N","Q","U","V","X","Z"]  # Jan..Dec padrão CME

def _safe_month_index(code: str) -> int:
    try:
        return MONTH_CODES.index(code)
    except Exception:
        return MONTH_CODES.index("Z")  # fallback

# -------------------- TOPO: PARÂMETROS --------------------
st.markdown("## Parâmetros de Mercado")

# Linha 1 — Spot, r, q, Modelo
cA, cB, cC, cE = st.columns([1, 1, 1, 1])
with cA:
    spot = st.number_input("Spot (S)", value=float(st.session_state.structure.spot),
                           min_value=0.0001, step=1.0, format="%.6f")
with cB:
    rate = st.number_input("r (a.a.)", value=0.05, step=0.005, format="%.6f",
                           help="Taxa livre de risco (contínua aprox. OK).")
with cC:
    divq = st.number_input(
        "q / yield (a.a.)", value=0.00, step=0.005, format="%.6f",
        help="Carry/dividend yield. Em BS entra como custo de carrego; em B76 só importa se F for derivado de S."
    )
with cE:
    model = st.radio("Modelo", options=["bs", "black76"], index=0,
                     help="bs = Black-Scholes (spot); black76 = Black-76 (forward)")

# Linha 2 — Datas & Metadados de contrato
st.markdown("### Datas e metadados")
m1, m2, m3, m4, m5 = st.columns([1, 1, 1, 1, 2])
with m1:
    start_date = st.date_input("Data início", value=st.session_state.global_meta["start_date"])
with m2:
    end_date = st.date_input("Data fim", value=st.session_state.global_meta["end_date"])
with m3:
    commodity_code = st.text_input("Commodity code", value=st.session_state.global_meta["commodity_code"], placeholder="ex.: CL, W, DI1")
with m4:
    contract_month = st.selectbox("Mês do contrato", options=MONTH_CODES,
                                  index=_safe_month_index(st.session_state.global_meta["contract_month"]))
with m5:
    contract_year = st.number_input("Ano (duas casas)", value=int(st.session_state.global_meta["contract_year"]),
                                    min_value=0, max_value=99, step=1)

# Normalização de datas e cálculo de T (anos)
if end_date <= start_date:
    end_date = start_date + timedelta(days=1)  # força T > 0
T_days = (end_date - start_date).days
time_T = max(T_days / 365.25, 1.0/365.25)  # mínimo ~1 dia

# Exibe T derivado para o usuário (somente leitura)
st.caption(f"⏱️ **Tempo até expiração (T)** derivado das datas: **{time_T:.6f} anos**  \
(~{T_days} dias de calendário). Edite as datas para alterar T.")

# Atualiza state
st.session_state.structure.spot = spot
st.session_state.global_meta.update({
    "commodity_code": commodity_code,
    "contract_month": contract_month,
    "contract_year": int(contract_year),
    "start_date": start_date,
    "end_date": end_date,
})

# **Sincroniza T em TODAS as pernas** com o T derivado
for leg in st.session_state.structure.legs:
    leg.T = time_T

# Explicação de q / yield (curta e direta)
with st.expander("Entenda o papel de **q / yield** na precificação"):
    st.markdown("""
- **Black-Scholes (BS)**: `q` entra como **custo de carrego** contínuo (dividendos/financiamento).  
  - Forward teórico: \\(F = S\\,e^{(r-q)T}\\).  
  - **Calls** ficam **mais baratas** quando `q` **sobe** (menor crescimento esperado do spot).  
  - **Puts** ficam **mais caras** com `q` **alto** (spot “carregado” para baixo).
- **Black-76 (B76)**: você **preça no forward**.  
  - Se **informa F direto**, `q` não aparece no preço.  
  - Se **não informa F**, `q` **entra** apenas na **construção** de \\(F=S e^{(r-q)T}\\).
""")

# Cenários
st.markdown("### Cenários para gráficos")
cS1, cS2, cS3 = st.columns([1, 1, 1])
with cS1:
    pct_down = st.number_input("Queda %", value=0.10, step=0.01, min_value=0.0, max_value=1.0, format="%.2f")
with cS2:
    pct_up = st.number_input("Alta %", value=0.10, step=0.01, min_value=0.0, max_value=1.0, format="%.2f")
with cS3:
    n_pts = st.number_input("Pontos (grid)", value=101, step=10, min_value=11)

# -------------------- UTILS --------------------
def effective_forward_or_none(model: str, S: float, r: float, q: float, T: float, F_text: str) -> tuple[float | None, str]:
    if model != "black76":
        return None, "Modelo BS (spot) — Forward não se aplica."
    F_text = (F_text or "").strip()
    if F_text:
        try:
            return float(F_text), "Usando F informado pelo usuário."
        except Exception:
            return None, "Forward inválido; deixe em branco para usar F = S·e^{(r−q)T}."
    return S * math.exp((r - q) * T), "F não informado — usando F = S·e^{(r−q)T}."

def price_bounds(model: str, opt_type: str, S: float, K: float, T: float, r: float, q: float, F_eff: float | None):
    df_r = math.exp(-r * T); df_q = math.exp(-q * T)
    if model == "bs":
        if opt_type == "call":
            lower = max(df_q * S - df_r * K, 0.0); upper = df_q * S
        else:
            lower = max(df_r * K - df_q * S, 0.0); upper = df_r * K
        return lower, upper, "BS Paridade: C − P = S·e^(−qT) − K·e^(−rT)"
    else:
        F_ = F_eff if F_eff is not None else S * math.exp((r - q) * T)
        if opt_type == "call":
            lower = max(0.0, df_r * (F_ - K)); upper = df_r * F_
        else:
            lower = max(0.0, df_r * (K - F_)); upper = df_r * K
        return lower, upper, "B76 Paridade: C − P = e^(−rT)·(F − K)"

def to_float_or_none(x: str):
    x = (x or "").strip()
    if not x: return None
    try: return float(x)
    except: return None

# -------------------- ABAS --------------------
tabs = st.tabs(["📐 Pricer", "🧩 Estruturas", "📈 Gráficos", "📋 Tabela"])
tab_pricer, tab_struct, tab_plot, tab_table = tabs

# -------------------- PRICER --------------------
with tab_pricer:
    st.subheader("Pricer / Vol Implícita / Gregas")

    with st.form("pricer_form", clear_on_submit=False):
        ctop1, ctop2, ctop3, ctop4, ctop5 = st.columns(5)
        with ctop1:
            opt_type = st.selectbox("Tipo", options=["call", "put"])
        with ctop2:
            K = st.number_input("Strike (K)", value=100.0, min_value=0.0001, step=1.0, format="%.6f")
        with ctop3:
            if model == "black76":
                F_opt = st.text_input("Forward (B76) [opcional]", value="",
                                      help="Se você tem o futuro/forward, informe. Se vazio, uso F = S·e^{(r−q)T}.")
            else:
                F_opt = ""
        with ctop4:
            vol_in = st.text_input("Vol (se quiser PRECIFICAR) [% a.a.]", value="")
        with ctop5:
            px_in = st.text_input("Preço (se quiser IV)", value="")
        submit = st.form_submit_button("Calcular")

    # Info: F efetivo + bounds (usando time_T derivado)
    F_eff, F_msg = effective_forward_or_none(model, spot, rate, divq, time_T, F_opt)
    low_b, up_b, parity_note = price_bounds(model, opt_type, spot, K, time_T, rate, divq, F_eff)
    inf1, inf2, inf3 = st.columns([1, 1, 2])
    with inf1: st.metric("F efetivo (se B76)", ("—" if F_eff is None else f"{F_eff:.6f}"))
    with inf2: st.metric("Limite Inferior", f"{low_b:.6f}")
    with inf3: st.metric("Limite Superior", f"{up_b:.6f}")
    st.caption(f"ℹ️ {F_msg}  |  {parity_note}")

    if submit:
        vol_input = to_float_or_none(vol_in)
        price_target = to_float_or_none(px_in)
        F = F_eff if model == "black76" else None
        try:
            if price_target is not None and vol_input is None:
                if not (low_b - 1e-12 <= price_target <= up_b + 1e-12):
                    st.warning(f"Preço alvo **{price_target:.6f}** está fora dos limites [{low_b:.6f}, {up_b:.6f}].")
                iv = implied_vol(target_price=price_target, model=model, opt_type=opt_type,
                                 S=spot, K=K, T=time_T, r=rate, q=divq, F=F)
                px = price_option(model, opt_type, spot, K, time_T, rate, iv, divq, F)
                g = greeks(model, opt_type, spot, K, time_T, rate, iv, divq, F)
                st.success(f"Vol implícita: **{iv*100:.4f}% a.a.** | Preço teórico: **{px:.6f}**")
                st.json({**{"vol(%)": iv*100, "price": px}, **g})
            elif vol_input is not None and price_target is None:
                if float(vol_input) <= 0:
                    st.error("Vol deve ser > 0 para precificação.")
                else:
                    vol_dec = float(vol_input)/100.0
                    px = price_option(model, opt_type, spot, K, time_T, rate, vol_dec, divq, F)
                    if not (low_b - 1e-12 <= px <= up_b + 1e-12):
                        st.warning(f"Preço teórico {px:.6f} (vol={float(vol_input):.4f}%) fora dos limites [{low_b:.6f}, {up_b:.6f}].")
                    g = greeks(model, opt_type, spot, K, time_T, rate, vol_dec, divq, F)
                    st.info(f"Preço teórico: **{px:.6f}** (vol={float(vol_input):.4f}% a.a.)")
                    st.json({"price": px, **g})
            else:
                st.warning("Preencha **somente um**: Vol **ou** Preço.")
        except Exception as e:
            st.error(f"Erro no cálculo: {e}")

# -------------------- ESTRUTURAS --------------------
with tab_struct:
    st.subheader("Montador de Estruturas")

    # Modo de adição
    mode = st.selectbox("Modo de adição", ["Leg a leg", "Estrutura completa"], index=0)
    st.caption("Escolha **Leg a leg** para inserir/editar pernas individualmente, ou **Estrutura completa** para adicionar presets.")

    # ---- Ações de limpeza ----
    cc1, cc2 = st.columns([1,1])
    with cc1:
        if st.button("🧹 Limpar **todas** as pernas"):
            st.session_state.structure = OptionStructure(spot=spot)
            st.success("Estrutura zerada.")
    with cc2:
        legs_present = st.session_state.structure.legs
        if legs_present:
            idx_del = st.number_input("Remover perna (idx)", min_value=0, max_value=len(legs_present)-1, value=0, step=1)
            if st.button("Remover linha (idx)"):
                try:
                    st.session_state.structure.remove_leg(int(idx_del))
                    st.warning(f"Perna {int(idx_del)} removida.")
                except Exception as e:
                    st.error(f"Erro ao remover: {e}")

    st.markdown("---")

    # ---- Inserção conforme modo ----
    if mode == "Leg a leg":
        with st.form("add_leg_form", clear_on_submit=True):
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            with c1: leg_side = st.selectbox("Side", ["long", "short"])
            with c2: leg_type = st.selectbox("Tipo", ["call", "put"])
            with c3: leg_qty  = st.number_input("Qty", value=1.0, step=1.0)
            with c4: leg_K    = st.number_input("Strike K", value=float(round(spot)), step=1.0, format="%.6f")
            with c5:
                st.text_input("T (anos)", value=f"{time_T:.6f}", disabled=True,
                              help="T é derivado automaticamente das datas acima.")
            with c6: leg_vol_pct = st.text_input("Vol [% a.a.] (opcional)", value="")
            m1, m2, m3 = st.columns(3)
            with m1:
                leg_cc = st.text_input("Commodity code (perna)", value=st.session_state.global_meta["commodity_code"])
            with m2:
                leg_month = st.selectbox("Mês contrato (perna)", options=MONTH_CODES,
                                         index=_safe_month_index(st.session_state.global_meta["contract_month"]))
            with m3:
                leg_year = st.number_input("Ano (duas casas) (perna)",
                                           value=int(st.session_state.global_meta["contract_year"]),
                                           min_value=0, max_value=99, step=1)

            c7, c8, c9 = st.columns(3)
            with c7: leg_price_override = st.text_input("Preço de mercado (override) [opcional]", value="")
            with c8: leg_r = st.number_input("r (a.a.) perna", value=rate, step=0.005, format="%.6f")
            with c9: leg_q = st.number_input("q (a.a.) perna", value=divq, step=0.005, format="%.6f")

            submit_leg = st.form_submit_button("Adicionar perna")

        if submit_leg:
            def to_float_or_none_(x: str):
                x = (x or "").strip()
                if not x: return None
                try: return float(x)
                except: return None

            vol_leg = to_float_or_none_(leg_vol_pct)
            vol_leg = None if vol_leg is None else vol_leg/100.0
            price_ovr = to_float_or_none_(leg_price_override)

            new_leg = OptionLeg(
                opt_type=leg_type, side=leg_side, qty=leg_qty,
                K=leg_K, T=time_T, vol=vol_leg,  # <- usa T derivado
                price_override=price_ovr, model=model,
                r=leg_r, q=leg_q,
                commodity_code=leg_cc, contract_month=leg_month, contract_year=int(leg_year)
            )
            st.session_state.structure.add_leg(new_leg)
            st.success("Perna adicionada.")
    else:
        st.markdown("### Presets rápidos")
        csp1, csp2, csp3 = st.columns(3)
        with csp1:
            if st.button("Call Spread (+K1 / -K2)"):
                s = make_call_spread(spot, K1=spot*0.98, K2=spot*1.02, T=time_T, vol=0.25, r=rate, q=divq, model=model)
                for lg in s.legs:
                    lg.commodity_code = st.session_state.global_meta["commodity_code"]
                    lg.contract_month = st.session_state.global_meta["contract_month"]
                    lg.contract_year  = int(st.session_state.global_meta["contract_year"])
                st.session_state.structure.legs.extend(s.legs)
                st.success("Call Spread adicionada.")
        with csp2:
            if st.button("Butterfly (call)"):
                s = make_butterfly(spot, K1=spot*0.95, K2=spot, K3=spot*1.05, T=time_T, vol=0.25, r=rate, q=divq, model=model, kind="call")
                for lg in s.legs:
                    lg.commodity_code = st.session_state.global_meta["commodity_code"]
                    lg.contract_month = st.session_state.global_meta["contract_month"]
                    lg.contract_year  = int(st.session_state.global_meta["contract_year"])
                st.session_state.structure.legs.extend(s.legs)
                st.success("Butterfly (call) adicionada.")
        with csp3:
            if st.button("3-Way (short put / long put baixa / short call)"):
                s = make_three_way(spot, K_put_sold=spot*0.97, K_call_sold=spot*1.03, K_put_bought=spot*0.90,
                                   T=time_T, vol=0.25, r=rate, q=divq, model=model)
                for lg in s.legs:
                    lg.commodity_code = st.session_state.global_meta["commodity_code"]
                    lg.contract_month = st.session_state.global_meta["contract_month"]
                    lg.contract_year  = int(st.session_state.global_meta["contract_year"])
                st.session_state.structure.legs.extend(s.legs)
                st.success("3-Way adicionada.")

    st.markdown("---")

    # ------- Tabela EDITÁVEL -------
    legs = st.session_state.structure.legs
    rows = []
    for i, leg in enumerate(legs):
        rows.append({
            "idx": i,
            "commodity_code": leg.commodity_code,
            "contract_month": leg.contract_month,
            "contract_year": leg.contract_year,
            "model": leg.model,
            "side": leg.side,
            "type": leg.opt_type,
            "qty": leg.qty,
            "K": leg.K,
            "T (anos)": leg.T,  # mostra T aplicado
            "vol_%": (None if leg.vol is None else leg.vol*100.0),
            "price_override": leg.price_override,
            "r": leg.r,
            "q": leg.q,
            "premium_cash": leg.premium(spot),  # negativo = custo (long), positivo = crédito (short)
        })
    edit_df = pd.DataFrame(rows)

    st.caption("💡 **premium_cash**: negativo = **CUSTO** (long); positivo = **CRÉDITO** (short).  \
T é **derivado das datas** e é aplicado automaticamente em todas as pernas.")
    if len(edit_df) > 0:
        edited = st.data_editor(
            edit_df,
            use_container_width=True,
            column_config={
                "side": st.column_config.SelectboxColumn("side", options=["long", "short"]),
                "type": st.column_config.SelectboxColumn("type", options=["call", "put"]),
                "model": st.column_config.SelectboxColumn("model", options=["bs", "black76"]),
                "contract_month": st.column_config.SelectboxColumn("contract_month", options=MONTH_CODES),
                "vol_%": st.column_config.NumberColumn("vol_%", help="Vol anual em % (ex.: 25 para 25%)"),
                "T (anos)": st.column_config.NumberColumn("T (anos)", help="Somente leitura (vem das datas)."),
            },
            disabled=["idx", "premium_cash", "T (anos)"],  # T não editável aqui
            hide_index=True,
            num_rows="fixed",
        )

        if st.button("Aplicar alterações na estrutura"):
            try:
                for _, row in edited.iterrows():
                    i = int(row["idx"])
                    leg = legs[i]
                    leg.commodity_code = None if pd.isna(row["commodity_code"]) else str(row["commodity_code"])
                    leg.contract_month = None if pd.isna(row["contract_month"]) else str(row["contract_month"])
                    leg.contract_year  = None if pd.isna(row["contract_year"]) else int(row["contract_year"])
                    leg.model = str(row["model"])
                    leg.side  = str(row["side"])
                    leg.opt_type = str(row["type"])
                    leg.qty   = float(row["qty"])
                    leg.K     = float(row["K"])
                    # leg.T é controlado pelas datas; não sobrescrevemos pelo grid
                    v = row["vol_%"]
                    leg.vol   = (None if pd.isna(v) else float(v)/100.0)
                    leg.price_override = (None if pd.isna(row["price_override"]) else float(row["price_override"]))
                    leg.r     = float(row["r"])
                    leg.q     = float(row["q"])
                st.success("Estrutura atualizada.")
            except Exception as e:
                st.error(f"Erro ao aplicar alterações: {e}")
    else:
        st.info("Nenhuma perna adicionada ainda.")

# -------------------- GRÁFICOS --------------------
with tab_plot:
    st.subheader("Payoff & PnL (na expiração) — visual limpo")

    if st.session_state.structure.legs:
        df = st.session_state.structure.scenario_grid(pct_down=pct_down, pct_up=pct_up, n=int(n_pts))

        import matplotlib.pyplot as plt

        # --- Gráfico principal: minimalista (azul = PnL, cinza = Payoff) ---
        fig, ax = plt.subplots()
        ax.plot(df["S"], df["payoff_expiry_total"], color="#8a8a8a", linewidth=1.5, label="Payoff bruto (sem prêmio)")
        ax.plot(df["S"], df["PnL_expiry_total"],    color="#1f77b4", linewidth=2.25, label="PnL líquido (com prêmio)")

        # Apenas uma referência visual clara: spot atual
        ax.axvline(st.session_state.structure.spot, color="black", linestyle=":", linewidth=1)

        ax.set_xlabel("S (preço do subjacente)")
        ax.set_ylabel("Valor")
        ax.grid(True, alpha=0.2)
        ax.legend()
        st.pyplot(fig, clear_figure=True)

        # --- Payoff por perna (opcional) ---
        with st.expander("Ver payoffs por perna (long=verde, short=vermelho)"):
            fig2, ax2 = plt.subplots()
            for i, leg in enumerate(st.session_state.structure.legs):
                col = f"payoff_expiry_leg{i}"
                if col in df.columns:
                    color = "#2ca02c" if leg.side == "long" else "#d62728"  # verde / vermelho
                    ax2.plot(
                        df["S"], df[col],
                        linestyle="--", linewidth=1.25, color=color,
                        label=f"{leg.side} {leg.opt_type} K={leg.K:g} (qty={leg.qty:g})"
                    )
            ax2.axvline(st.session_state.structure.spot, color="black", linestyle=":", linewidth=1)
            ax2.set_xlabel("S")
            ax2.set_ylabel("Payoff por perna (expiração)")
            ax2.grid(True, alpha=0.2)
            ax2.legend(ncol=2, fontsize=8)
            st.pyplot(fig2, clear_figure=True)
    else:
        st.info("Adicione pernas na aba **Estruturas** para visualizar os gráficos.")


# -------------------- TABELA --------------------
with tab_table:
    st.subheader("Resumo Estrutural: Prêmio (Custo/Crédito), Gregas e PnL")
    if st.session_state.structure.legs:
        legs_tbl = st.session_state.structure.legs_table().copy()
        legs_tbl["cash_flag"] = np.where(legs_tbl["premium"] < 0, "CUSTO", "CRÉDITO")
        st.dataframe(legs_tbl, use_container_width=True)

        agg = st.session_state.structure.greeks()
        premium_total = st.session_state.structure.value()
        colA, colB = st.columns(2)
        with colA:
            st.markdown("**Totais**")
            st.json({
                "premium_total (neg=custo)": premium_total,
                **agg
            })

        df = st.session_state.structure.scenario_grid(pct_down=pct_down, pct_up=pct_up, n=int(n_pts))
        S_dn = st.session_state.structure.spot * (1 - pct_down)
        S_up = st.session_state.structure.spot * (1 + pct_up)
        def interp(df, x, ycol="PnL_expiry_total"):
            return float(np.interp(x, df["S"].values, df[ycol].values))
        pnl_dn = interp(df, S_dn)
        pnl_spot = interp(df, st.session_state.structure.spot)
        pnl_up = interp(df, S_up)
        with colB:
            st.markdown("**PnL estimado (expiração)**")
            st.json({
                f"PnL @ S*(1-{int(pct_down*100)}%)": pnl_dn,
                "PnL @ Spot": pnl_spot,
                f"PnL @ S*(1+{int(pct_up*100)}%)": pnl_up
            })
    else:
        st.info("Nada a mostrar ainda. Monte uma estrutura na aba **Estruturas**.")
