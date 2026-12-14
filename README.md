# The Hidden Reality of Global Agricultural Warming (1990–2021)

**Course:** CSC17104 — Programming for Data Science (Faculty of Information Technology, VNU-HCM University of Science)  
**Submission:** December 14, 2026 · **Presentation:** December 15, 2026

An end-to-end, reproducible data science study of global agricultural greenhouse gas ($\text{CH}_4$, $\text{CO}_2$, $\text{N}_2\text{O}$) emissions from 1990 to 2021—using strictly a single FAOSTAT dataset with zero external merges—to uncover how land-use $\text{CO}_2$ volatility masks rising on-farm emissions, geopolitical breakups distort inequality trends, and physical gas regimes govern 3-year machine-learning forecastability.

---

## 1. Team Members, Ownership & Task Breakdown

| Member | Student ID | Owned Questions (2 each) | Shared Engineering & Documentation Responsibilities |
| :--- | :---: | :--- | :--- |
| **Nguyễn Duy Đức** | `24127155` | **N1** (Global Decline Paradox & GWP Flip)<br>**N2** (Concentration & Breakup Artifact) | `src/config.py`, `src/data_utils.py`, Notebook 01 §3.1 (Data Collection), Slide Hook & Synthesis |
| **Nguyễn Khánh Linh** | `24127198` | **N4** (Heavy-Tailed Volatility & Shocks)<br>**N5** ($\text{CH}_4 \to \text{N}_2\text{O}$ Fingerprint Shift) | `src/stats_utils.py`, Notebook 01 §3.2 (Data Exploration), Data Traps Audit |
| **Nguyễn Thúy Hằng** | `24127359` | **N7** (Post-2015 Paris Slowdown Check)<br>**M1** (3-Year-Ahead $\text{CO}_2\text{e}$ Forecasting — ML) | `src/plotting.py`, `src/ml_utils.py`, Repository Setup, `environment.yml`, `README.md`, `slides.pdf` |

---

## 2. Dataset Description, Provenance & License

- **Dataset Title:** *Global Greenhouse Gas Emissions from Agriculture* (1990–2021)
- **Kaggle URL:** [`https://www.kaggle.com/datasets/muhammadaammartufail/global-greenhouse-gas-emissions-from-agriculture`](https://www.kaggle.com/datasets/muhammadaammartufail/global-greenhouse-gas-emissions-from-agriculture)
- **Kaggle Curator & Update Date:** Muhammad Aammar Tufail · Last updated `2026-01-21`
- **Original Organization & Citation:** Food and Agriculture Organization of the United Nations (FAO), **FAOSTAT** — *Emissions Totals (Domain `GT`, Item `Emissions on agricultural land`, `FAO TIER 1`)* (`https://www.fao.org/faostat/`). Citation: *Food and Agriculture Organization of the United Nations (FAO). (2023). Emissions Totals - Agricultural Land. FAOSTAT Database.*
- **License:** **Creative Commons Attribution 4.0 International (`CC BY 4.0`)** ([`https://creativecommons.org/licenses/by/4.0/`](https://creativecommons.org/licenses/by/4.0/)).
- **Dimensions & Structure:** `22,216 rows × 17 columns` (`243` areas × `3` gases × up to `32` years, in kilotonnes `kt`). After dropping 9 constant metadata columns (`FAO TIER 1`, `kt`, `Flag = E`), 100%-missing `Note`, redundant code columns, and the exact double-counting aggregate `China` (`M49 = 159`), the cleaned panel spans **`22,120` long rows** (`7,384` wide country-year rows across `242` areas, plus `6,645` rows across reconstructed 1990 geopolitical blocs).
- **Primary Warming Metric:** **IPCC AR6 GWP100** ($\text{CO}_2 = 1$, non-fossil $\text{CH}_4 = 27.0$, $\text{N}_2\text{O} = 273$), with **IPCC AR5 GWP100** ($1 / 28 / 265$) and **IPCC AR6 GWP20** ($1 / 79.7 / 273$) tested in robustness checks.

### Declared Existing Public Work (Kaggle Code Tab)
To adhere to academic integrity (§2), all 11 public notebooks listed under the dataset's Kaggle Code tab are declared below along with how our study differs:

| # | Public Notebook Title | Author(s) | Link | How Our Project Differs |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Trends of GHGs from Agricultural Practicing *(Pinned)* | Muhammad Aammar Tufail | [Kaggle](https://www.kaggle.com/code/muhammadaammartufail/trends-of-ghgs-from-agricultural-practicing) | Descriptive EDA on raw `kt`. We deduplicate `China`, convert to IPCC `CO2e` (`AR6_100` vs `GWP20`), decompose drivers, and run block-bootstrap CIs. |
| 2 | Time Series Forecasting: Greenhouse Gas Emissions | Muhammad Aammar Tufail | [Kaggle](https://www.kaggle.com/code/muhammadaammartufail/time-series-forecasting-greenhouse-gas-emissions) | Standard forecasting demo. We build a 216-country strictly causal 3-yr `sklearn.Pipeline` panel model with leakage audit, expanding-year CV, persistence baseline, subgroup/range error analysis, and permutation importance. |
| 3 | Agriculture GHG Emissions — Data Analysis | Wasiq Ali | [Kaggle](https://www.kaggle.com/code/wasiqaliyasir/agriculture-ghg-emissions-data-analysis) | Descriptive charts without statistical tests, bloc reconstruction, or ML. |
| 4 | Global Agriculture GHG Emissions (1990–2021) \| EDA | Shadat Ali | [Kaggle](https://www.kaggle.com/code/shadatali/global-agriculture-ghg-emissions-1990-2021-eda) | Forked exploratory notebook; lacks GWP accounting and uncertainty checks. |
| 5 | Análise Exploratória de Dados: Emissões de GEE na... | Jadson Chagas | [Kaggle](https://www.kaggle.com/code/jadsonchagas/an-lise-explorat-ria-de-dados-emiss-es-de-gee-na) | Portuguese general EDA. |
| 6 | Global Agricultural Methane Emissions Analysis | Babar Ali Khan | [Kaggle](https://www.kaggle.com/code/babaralikhan098com/global-agricultural-methane-emissions-analysis) | Single-gas (`CH4`) focus; does not analyze paired 3-gas volatility or $\text{CH}_4/\text{N}_2\text{O}$ shifts. |
| 7 | EDA-Trends-in-Agricultural-Greenhouse-gas-emission | Muhammad Hassnain | [Kaggle](https://www.kaggle.com/code/hassnain973/eda-trends-in-agricultural-greenhouse-gas-emission) | Descriptive EDA only. |
| 8 | Analysis of Agricultural GHG Emissions | Anila Bukhari | [Kaggle](https://www.kaggle.com/code/anilabukhari/analysis-of-agricultural-ghg-emissions) | Descriptive EDA only. |
| 9 | Global GHG Emissions in Agriculture (1990–2021) | Hassan Jameel Ahmed, Muhammad Aammar Tufail | [Kaggle](https://www.kaggle.com/code/hassanjameelahmed/global-ghg-emissions-in-agriculture-1990-2021) | Overview EDA only. |
| 10 | Planetary Health Index GPU Training | Abhinav Nehra | [Kaggle](https://www.kaggle.com/code/abhinavnehra/planetary-health-index-gpu-training) | Multi-dataset (20 sources) GPU index modeling unrelated to our questions. |
| 11 | EDA on Global Agricultural GHG Emissions | M. Khurram Shahzad, Muhammad Aammar Tufail | [Kaggle](https://www.kaggle.com/code/mkhurramshahzad33/eda-on-global-agricultural-ghg-emissions) | Overview EDA only. |

---

## 3. Research Questions

1. **N1 (Nguyễn Duy Đức — `D2–D6`):** *Did global agricultural GHG emissions really fall between 1990 and 2021 once all three gases are expressed in $\text{CO}_2\text{e}$? Which gases drove the change, and does the conclusion survive a switch from a 100-year to a 20-year warming horizon?*
2. **N2 (Nguyễn Duy Đức — `D2–D6`):** *Have global agricultural emissions become less concentrated among top emitters since 1990, and does any deconcentration survive (a) reconstructing pre-1992 geopolitical blocs, (b) separating land-use $\text{CO}_2$ from non-$\text{CO}_2$, and (c) switching warming horizons?*
3. **N4 (Nguyễn Khánh Linh — `D2–D6`):** *Within the same countries, how do typical year-to-year fluctuations compare with extreme shocks across $\text{CO}_2$, $\text{CH}_4$, and $\text{N}_2\text{O}$—and is land-use $\text{CO}_2$ calmer in normal years yet far more explosive in tail years, even after controlling for country emission scale?*
4. **N5 (Nguyễn Khánh Linh — `D2–D6`):** *Across countries, has the warming balance between methane and nitrous oxide shifted between 1990 and 2021, and does the direction depend on country emission scale or starting dominant-gas profile?*
5. **N7 (Nguyễn Thúy Hằng — `D2–D6`):** *Did country-level agricultural emission growth decelerate after 2015 (`2016–2021` vs. `2006–2015`)? Is any slowdown specific to certain gases, and does it survive excluding COVID-19 years (`2020–2021`) and testing placebo cutoff years?*
6. **M1 (Nguyễn Thúy Hằng — ML §3.3 Items 1–6):** *Using only multi-gas emissions history available in year $t$, can machine learning forecast a country's agricultural $\text{CO}_2\text{e}$ three years ahead ($t+3$) more accurately than assuming no change—and for which kinds of countries is agricultural warming actually forecastable?*

---

## 4. Key Findings

1. **The Global Decline Is an Accounting Illusion (`N1`):** Under `AR6 GWP100` (`1990–92` vs. `2019–21`), global agricultural GHG dipped **`-3.83%`** (`-435.7 Mt CO₂e`, 95% block-bootstrap CI `[-7.83%, +0.61%]`) solely because land-use $\text{CO}_2$ fell **`-20.68%`** (`-1,252.5 Mt`). Meanwhile, on-farm $\text{CH}_4$ (`+10.17%`) and $\text{N}_2\text{O}$ (`+25.97%`) drove combined non-$\text{CO}_2$ emissions up **`+15.36%`** (`[+13.93%, +21.99%]`). Excluding 3 tropical land-use outliers (Indonesia, Brazil, DR Congo) flips the global trend to **`+4.66%`**, and switching to `AR6 GWP20` flips it to **`+1.49%`** (`[-1.93%, +6.00%]`).
2. **Genuine Diffusion—After Stripping Out a 21.7% Breakup Artifact (`N2`):** Across 198 balanced reconstructed 1990-boundary blocs, Gini fell from **`0.8332` to `0.8119`** and effective equal emitters ($1/\text{HHI}$) rose from **`16.9` to `22.2`**. Top-10 bloc share fell **`-5.23 pp`** vs. **`-6.68 pp`** on raw reported entities—proving **`21.7%`** of the apparent raw Top-10 drop was an artifact of USSR/Yugoslavia/Sudan breakups, while **`78.3%`** was genuine diffusion led by $\text{CO}_2$ (`Gini 0.874 → 0.847`).
3. **Most Surprising Finding — $\text{CO}_2$'s Calm-Normal / Explosive-Tail Paradox (`N4`):** Within `113` paired countries (`> 1 kt` all 3 gases), $\text{CO}_2$ is the **calmest** gas in typical years (`0.86%` median $|\\Delta\\log|$ vs. `2.49%` $\text{CH}_4$ and `3.57%` $\text{N}_2\text{O}$, Friedman $p = 5.18 \times 10^{-10}$), yet has a **`6.38×` tail-to-median jump** (`p95 / median`, vs. `3.66×` and `3.49×`, Holm $p < 10^{-11}$) and `28.88%` median worst-year shock. Just two countries—Indonesia (`57.0%`) and Brazil (`10.5%`)—drive **`67.5%`** of all global absolute year-over-year $\text{CO}_2$ mass swings.
4. **$\text{CH}_4 \to \text{N}_2\text{O}$ Shift (`N5`) & Hidden Post-2015 Deceleration (`N7`):** Between `1990–92` and `2019–21`, **`63.5%`** of `137` countries shifted toward higher $\text{N}_2\text{O}$ relative to $\text{CH}_4$ (median $\\Delta\\log R = -0.0542$, $p = 4.16 \times 10^{-5}$), even as the marginal cross-country median edged up (`1.757 → 1.781`). After 2015, total $\text{CO}_2\text{e}$ showed zero deceleration (`Holm p = 1.00`), whereas on-farm $\text{CH}_4$ (`-0.526 pp/yr`, `p = 0.0042`) and combined non-$\text{CO}_2$ (`-0.500 pp/yr`, `p = 0.0077`) slowed significantly—holding ex-COVID (`p = 0.0123`) while placebo cutoffs (`2000, 2005, 2010`) remained null.
5. **Forecastability Follows Physical Regimes (`M1`):** Persistence ($\hat{y}_{t+3} = y_t$) is a tough baseline (`Test MAE = 0.07678`, `WAPE = 7.47%`), beating naive trend drift (`0.13703`, `-78.5%` skill). Our CV-locked `HistGradientBoosting (L1)` pipeline (`MAE = 0.07504`, `WAPE = 6.88%`, `+2.27%` overall skill) beats persistence specifically in **non-$\text{CO}_2$-dominated countries (`+4.37%` skill)**, **calmest-volatility nations (`+19.10%`)**, and **directly on the non-$\text{CO}_2$ target (`+4.60%`, 95% CI `[+0.00084, +0.00627]`)**, while shock-driven $\text{CO}_2$-dominated nations remain unpredictable (`-0.59%` skill).

---

## 5. Repository Structure & How to Run

```text
agri-ghg-emissions/
├── README.md
├── environment.yml
├── LLM_USAGE.md
├── .gitignore
├── data/
│   ├── raw/                     # place global_greenhouse_gas_emission_from_agriculture.csv here
│   └── processed/               # generated by Notebook 01
├── src/
│   ├── config.py                # paths, GWP constants, BLOC_MAP, palette
│   ├── data_utils.py            # AuditLogger, cleaning C1-C6, CO2e, bloc reconstruction
│   ├── stats_utils.py           # Theil-Sen, Mann-Kendall, block/cluster bootstrap, Gini, Holm
│   ├── plotting.py              # consistent theme, axis/unit labels, figure export
│   └── ml_utils.py              # causal panel builder, expanding year_folds, WAPE/skill
├── notebooks/
│   ├── 01_collection_exploration.ipynb
│   ├── 02a_N1_global_paradox.ipynb
│   ├── 02b_N2_concentration.ipynb
│   ├── 02c_N4_volatility.ipynb
│   ├── 02d_N5_ch4_n2o_shift.ipynb
│   ├── 02e_N7_post_paris.ipynb
│   ├── 03_ml_question.ipynb
│   └── 04_summary_reflection.ipynb
├── reports/figures/             # generated 200-dpi PNG charts
└── slides.pdf                   # 12-slide presentation deck
```

### Reproducibility Instructions
1. **Create and activate the Conda environment:**
   ```bash
   conda env create -f environment.yml
   conda activate agri-ghg
   ```
2. **Download the raw dataset into `data/raw/`:**
   - Via Kaggle CLI:
     ```bash
     kaggle datasets download -d muhammadaammartufail/global-greenhouse-gas-emissions-from-agriculture -p data/raw --unzip
     ```
   - Or manually download `global_greenhouse_gas_emission_from_agriculture.csv` from [Kaggle](https://www.kaggle.com/datasets/muhammadaammartufail/global-greenhouse-gas-emissions-from-agriculture) and place it at `data/raw/global_greenhouse_gas_emission_from_agriculture.csv`.
3. **Run the notebooks strictly in order** (Notebook 01 exports the cleaned `data/processed/*.csv` files read by Notebooks `02a–04`):
   1. `notebooks/01_collection_exploration.ipynb`
   2. `notebooks/02a_N1_global_paradox.ipynb`
   3. `notebooks/02b_N2_concentration.ipynb`
   4. `notebooks/02c_N4_volatility.ipynb`
   5. `notebooks/02d_N5_ch4_n2o_shift.ipynb`
   6. `notebooks/02e_N7_post_paris.ipynb`
   7. `notebooks/03_ml_question.ipynb`
   8. `notebooks/04_summary_reflection.ipynb`
