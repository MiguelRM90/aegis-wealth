# 02 — Financial, Tax & Corpus Domain Rules

> **Scope**: Formal mathematical, regulatory, and fiscal specification for **Aegis Wealth**. Every formula and rule documented here is implemented in `backend/src/aegis_wealth/domain/` using pure Python and `decimal.Decimal` ([ADR-0010](./adr/0010-decimal-precision-rounding-and-serialization.md)), with zero LLM involvement in arithmetic.

---

## 1. Mathematical Precision & Rounding Policy ([ADR-0010](./adr/0010-decimal-precision-rounding-and-serialization.md))

1. **No IEEE 754 `float` in financial or tax logic**:
   - All monetary amounts (`Money`), percentages/rates (`Percentage`), and share quantities (`Shares`) are represented internally with `decimal.Decimal`.
2. **Quantization & Rounding**:
   - **Currency (`EUR`)**: quantized to `0.01` (`2` decimal places) using `decimal.ROUND_HALF_UP` (European euro rounding convention, Council Regulation (EC) No 1103/97).
   - **Share quantities**: quantized to `0.000001` (`6` decimal places) using `decimal.ROUND_HALF_UP`.
   - **Boundary quantization rule**: intermediate multi-step calculations retain full `Decimal` context precision (28 significant digits by default) and quantize **only at output boundaries** (final result DTOs, tax brackets output, persistence, and JSON serialization as strings).

---

## 2. Quantitative Financial Engines

### 2.1 ISIN Validation (`ISO 6166` / Luhn Mod-10 Double-Add-Double)
An International Securities Identification Number (**ISIN**) is a 12-character alphanumeric code:
- **Characters 1–2**: ISO 3166-1 alpha-2 country of domicile (`IE` = Ireland, `LU` = Luxembourg).
- **Characters 3–11**: 9-character alphanumeric National Securities Identifying Number (NSIN).
- **Character 12**: single check digit (`0–9`) computed via the **Luhn mod-10 algorithm** after converting letters `A–Z` to two-digit integers `10–35`.

### 2.2 Compounded Fee Erosion (*TER Drag*)
Given an initial lump sum $C_0$, an expected annual gross market return $r$, a total annual ongoing charge rate $\text{TER}$ (management fee + transaction cost drag extracted from the KID), and a horizon of $n$ years:

$$\text{Gross Terminal Wealth } W_{\text{gross}} = C_0 \cdot (1 + r)^n$$

$$\text{Net Terminal Wealth } W_{\text{net}} = C_0 \cdot (1 + r - \text{TER})^n$$

$$\text{Total Fee Drag } \Delta_{\text{TER}} = W_{\text{gross}} - W_{\text{net}}$$

When comparing two vehicles $A$ and $B$ tracking the same benchmark over $n$ years, the **relative cost opportunity loss** is $W_{\text{net}, A} - W_{\text{net}, B}$.

### 2.3 Dollar-Cost Averaging (DCA) vs. Value Averaging (DVA)
- **DCA**: fixed periodic contribution $P$ invested at each period's Net Asset Value ($\text{NAV}_t$), acquiring $\Delta s_t = P / \text{NAV}_t$ shares.
- **DVA**: target portfolio value grows by a fixed increment $V_t = t \cdot P$ (or compounded target path); the periodic contribution is adjusted dynamically as $C_t = V_t - (S_{t-1} \cdot \text{NAV}_t)$.

---

## 3. Spanish Personal Income Tax (IRPF) Specification ([ADR-0002](./adr/0002-spain-tax-jurisdiction.md))

Legal source: **Ley 35/2006, de 28 de noviembre, del Impuesto sobre la Renta de las Personas Físicas (LIRPF)** — Common Territory (*Territorio Común*, AEAT).

### 3.1 Acquisition Value, Transmission Value & FIFO Ordering (Art. 35 & Art. 37.2 LIRPF)
- **Homogeneous securities (*valores homogéneos*)**: shares or units sharing the same ISIN.
- **FIFO (*First-In, First-Out*, Art. 37.2 LIRPF)**: when selling a partial position of homogeneous securities, the units transmitted are strictly the earliest acquired units in chronological order.
- **Ancillary transaction costs (Art. 35 LIRPF)**:
  - Purchase brokerage fees increase the acquisition cost basis of the lot:
    $$\text{Cost Basis}_{\text{lot}} = (q_{\text{bought}} \cdot p_{\text{buy}}) + \text{Fee}_{\text{buy}}$$
  - Sale brokerage fees reduce the net transmission value:
    $$\text{Net Proceeds} = (q_{\text{sold}} \cdot p_{\text{sell}}) - \text{Fee}_{\text{sell}}$$
  - On partial lot consumption, acquisition cost basis is allocated proportionally to the fraction of shares sold from that lot.

### 3.2 Versioned Savings Tax Brackets (`TaxYearParameters` — Art. 66 & Art. 76 LIRPF)
Tax brackets are never hardcoded in algorithms; they are injected via an immutable `TaxYearParameters` value object indexed by `fiscal_year`:

| Taxable Savings Base Slice (`EUR`) | 2024 Marginal Rate | 2025 / 2026 Marginal Rate (Ley 7/2024) |
| :--- | :--- | :--- |
| `0.00` – `6,000.00` | `19%` | `19%` |
| `6,000.01` – `50,000.00` | `21%` | `21%` |
| `50,000.01` – `200,000.00` | `23%` | `23%` |
| `200,000.01` – `300,000.00` | `27%` | `27%` |
| `> 300,000.00` | `28%` | `30%` |

- **Withholding tax (*retención a cuenta*, Art. 101 LIRPF)**: `19%` applied at source on distributed dividends (`Dist`) and mutual fund redemptions (note: Spanish/foreign brokers do not apply the 19% withholding at source on listed ETF sales, though the full capital gain remains taxable in the annual IRPF return).

### 3.3 Two-Month Loss Deferral Rule (*Norma Anti-Aplicación*, Art. 33.5.f LIRPF)
- **Rule**: Capital losses arising from the sale of listed homogeneous securities (ETFs or listed funds on official EU secondary markets) **cannot be recognized in the current fiscal year** if the taxpayer acquires homogeneous securities (same ISIN) within the window **`[-2 months, +2 months]`** (`60` calendar days before or after the loss-making sale date).
- **Proportional deferral**: If $Q_{\text{sold}}$ shares are sold at a loss and $Q_{\text{repurchased}}$ shares are bought within the $\pm 2\text{-month}$ window, the blocked fraction of the loss is:
  $$\text{Blocked Ratio} = \min\left(1, \frac{Q_{\text{repurchased}}}{Q_{\text{sold}}}\right)$$
- The deferred loss is not permanently lost; it is suspended and released when the replacement shares are definitively sold without triggering a new repurchase window.

### 3.4 Tax-Deferred Fund Transfers (*Régimen de Traspasos*, Art. 94.1.a LIRPF)
- **Eligibility**: Collective Investment Undertakings (UCITS mutual/index funds, `vehicle_type == INDEX_FUND`) registered for distribution in Spain with $>500$ shareholders. **Listed ETFs (`vehicle_type == ETF`) are excluded.**
- **Tax subrogation mechanics**: Transferring capital from `Fund A` to `Fund B` triggers **$0.00\text{ EUR}$** in tax realization. Every FIFO `TaxLot` from `Fund A` is preserved in `Fund B` with its **original acquisition date** and **original EUR cost basis**, converting the share quantity by the ratio $\text{NAV}_A / \text{NAV}_B$.

### 3.5 Savings Base Compartments & Loss Netting (Art. 49 LIRPF)
The savings tax base (*Base Imponible del Ahorro*) is split into two compartments:
1. **RCM (*Rendimientos del Capital Mobiliario*)**: dividends from `Dist` funds/ETFs and fixed-income interest.
2. **GPP (*Ganancias y Pérdidas Patrimoniales*)**: capital gains and losses from ETF sales and fund redemptions.
- Positive and negative balances are first netted within each compartment.
- A net negative balance in one compartment may offset up to **`25%`** of the positive balance of the other compartment in the same fiscal year; any remaining uncompensated loss carries forward for **4 fiscal years**.

---

## 4. Curated 12-KID Corpus Specification ([ADR-0012](./adr/0012-market-data-and-document-corpus.md))

The corpus consists of **12 UCITS vehicles** (8 ETFs and 4 transferable Index Funds) selected to form **contrast pairs** across asset class, distribution policy (`Acc` vs. `Dist`), replication method (`PHYSICAL` vs. `SYNTHETIC`), currency hedging (`EUR Hedged` vs. unhedged), domicile (`IE` vs. `LU`), and Spanish tax transferability (Art. 94 LIRPF):

| # | ISIN | Official Vehicle Name | Type | Policy | Replication | Hedged | Ongoing Charges (TER) | Art. 94 Transferable | Contrast / Portfolio Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `LU1681048804` | Amundi S&P 500 UCITS ETF C EUR (`AUM5`) | `ETF` | `ACC` | `SYNTHETIC` | ❌ No | `0.15%` | ❌ No | US Equity core block (`LU` domicile, swap replication). |
| **2** | `IE00B5BMR087` | iShares Core S&P 500 UCITS ETF (`CSPX` / `SXR8`) | `ETF` | `ACC` | `PHYSICAL` | ❌ No | `0.07%` | ❌ No | **Direct `ACC` twin of #1**: lower TER (`0.07%`), physical replication, `IE` domicile. |
| **3** | `IE00B3XXRP09` | Vanguard S&P 500 UCITS ETF (`VUSA`) | `ETF` | `DIST` | `PHYSICAL` | ❌ No | `0.07%` | ❌ No | **Direct `DIST` twin of #1 & #2**: tests dividend tax drag under IRPF. |
| **4** | `LU0908500753` | Amundi Core Stoxx Europe 600 UCITS ETF Acc (`LYP6`) | `ETF` | `ACC` | `PHYSICAL` | ❌ No | `0.07%` | ❌ No | European Equity core block (600 companies, ultra-low `0.07%` TER). |
| **5** | `LU1437017350` | Amundi Index MSCI Emerging Markets UCITS ETF DR (C) (`10AF`) | `ETF` | `ACC` | `PHYSICAL` | ❌ No | `0.18%` | ❌ No | Emerging Markets Equity core block (`DR` = Direct physical replication). |
| **6** | `LU0659580079` | Xtrackers MSCI Japan UCITS ETF 4C EUR Hedged (`XMK9`) | `ETF` | `ACC` | `PHYSICAL` | ✅ `EUR` | `0.40%` | ❌ No | Japan Equity block with **JPY/EUR currency hedging** and higher TER (`0.40%`). |
| **7** | `IE0007201266` | Vanguard Pacific ex-Japan Stock Index Fund EUR Acc | `INDEX_FUND` | `ACC` | `PHYSICAL` | ❌ No | `0.16%` | ✅ Yes | Pacific ex-Japan block as a **Spanish tax-transferable Index Fund**. |
| **8** | `IE00B4L5Y983` | iShares Core MSCI World UCITS ETF (`SWDA` / `EUNL`) | `ETF` | `ACC` | `PHYSICAL` | ❌ No | `0.20%` | ❌ No | Single-ETF Developed World benchmark vs. multi-region ETF portfolio (#1+#4+#6+#7). |
| **9** | `IE00B03HD191` | Vanguard Global Stock Index Fund EUR Acc | `INDEX_FUND` | `ACC` | `PHYSICAL` | ❌ No | `0.18%` | ✅ Yes | **Transferable Index Fund twin of #8** (MSCI World). |
| **10** | `IE00BK5BQT80` | Vanguard FTSE All-World UCITS ETF (`VWCE`) | `ETF` | `ACC` | `PHYSICAL` | ❌ No | `0.22%` | ❌ No | All-World (Developed + Emerging) `ACC` twin. |
| **11** | `IE00B3RBWM25` | Vanguard FTSE All-World UCITS ETF (`VWRL`) | `ETF` | `DIST` | `PHYSICAL` | ❌ No | `0.22%` | ❌ No | **Direct `DIST` twin of #10 (`VWCE`)** for lexical/vector disambiguation. |
| **12** | `IE00B18GC888` | Vanguard Euro Government Bond Index Fund EUR Acc | `INDEX_FUND` | `ACC` | `PHYSICAL` | ❌ No | `0.12%` | ✅ Yes | Euro Sovereign Bond transferable Index Fund (`SRI 2–3`) for 80/20 rebalancing & Art. 94 transfers from #7 or #9. |
