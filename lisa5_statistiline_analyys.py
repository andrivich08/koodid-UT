# ================================================================
# LISA 5: STATISTILINE ANALÜÜS — MANN-WHITNEY U TESTID
#
# Viib läbi Mann-Whitney U testid kõigi põhivõrdluste ja
# narratiivse alamvalimi võrdluste jaoks.
#
# Kasutatakse mitteparameetrilist testi sest metakognitiivsete
# juhtumite jaotused on tugevalt asümmeetrilised (palju nullväärtusi).
#
# Sisendfailid:
#   - scores_kaggle_all_chunks_combined.json (Kaggle Pool 1)
#   - scores_journal_gpt_all.json (Kaggle Pool 2)
#   - metacognition_scores_all_chunks_verified.json (WildChat Pool 1)
#   - metacognition_scores_all_chunks__1_.json (WildChat Pool 2)
#   - wildchat_pikad_skoorid.csv (WildChat pikad)
#   - kysimus_analyys.csv (küsimuslikkuse analüüsi väljund)
#   - wildchat_pikad_kysimus_meta.csv (pikkade sessioonide küsimuslikkus)
#
# Nõutud teegid: pandas, json, scipy
# ================================================================

import json
import pandas as pd
from scipy import stats

# ================================================================
# LAADIMINE
# ================================================================

# Kaggle skoorid
with open("scores_kaggle_all_chunks_combined.json") as f:
    k1 = json.load(f)
with open("scores_journal_gpt_all.json") as f:
    k2 = json.load(f)
kaggle = [r["d2_total"] for r in k1 + k2]

# WildChat lühike skoorid
with open("metacognition_scores_all_chunks_verified.json") as f:
    wc1 = json.load(f)["results"]
with open("metacognition_scores_all_chunks__1_.json") as f:
    wc2 = json.load(f)["scores"]
wildchat_lyhike = [r["d2_total"] for r in wc1 + wc2]

# WildChat pikad skoorid
wildchat_pikad = pd.read_csv("wildchat_pikad_skoorid.csv")["d2_total"].tolist()

# Küsimuslikkuse analüüsi väljund (narratiivsed alamvalimid)
kysimus_df = pd.read_csv("kysimus_analyys.csv")
kaggle_narratiiv  = kysimus_df[(kysimus_df["corpus"] == "kaggle")   & (kysimus_df["question_ratio"] == 0)]["d2_total"].tolist()
wc_lyhike_narratiiv = kysimus_df[(kysimus_df["corpus"] == "wildchat") & (kysimus_df["question_ratio"] == 0)]["d2_total"].tolist()

# WildChat pikad narratiiv
wc_pikad_meta   = pd.read_csv("wildchat_pikad_kysimus_meta.csv")
wc_pikad_narratiiv = wc_pikad_meta[wc_pikad_meta["question_ratio"] == 0]["d2_total"].tolist()

# ================================================================
# MANN-WHITNEY U TEST
#
# Testib kas kahe grupi väärtuste jaotused on erinevad.
# alternative="two-sided" — testib mõlemas suunas.
# p < 0.05 = statistiliselt oluline erinevus
# ================================================================

def mann_whitney(a, b, label_a, label_b):
    stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    print(f"{label_a} vs {label_b}:")
    print(f"  n={len(a)} vs n={len(b)}")
    print(f"  Mediaan: {pd.Series(a).median():.3f} vs {pd.Series(b).median():.3f}")
    print(f"  Keskmine: {pd.Series(a).mean():.4f} vs {pd.Series(b).mean():.4f}")
    print(f"  U={stat:.0f}, p={p:.4f} {sig}")
    print()

# ================================================================
# PÕHIVÕRDLUSED
# ================================================================

print("=== PÕHIVÕRDLUSED ===\n")
mann_whitney(kaggle,          wildchat_lyhike, "Kaggle",         "WildChat lühike")
mann_whitney(kaggle,          wildchat_pikad,  "Kaggle",         "WildChat pikad")
mann_whitney(wildchat_lyhike, wildchat_pikad,  "WildChat lühike","WildChat pikad")

# ================================================================
# NARRATIIVNE ALAMVALIM
# ================================================================

print("=== NARRATIIVNE ALAMVALIM (küsimused eemaldatud) ===\n")
mann_whitney(kaggle_narratiiv, wc_lyhike_narratiiv, "Kaggle narratiiv", "WildChat lühike narratiiv")
mann_whitney(kaggle_narratiiv, wc_pikad_narratiiv,  "Kaggle narratiiv", "WildChat pikad narratiiv")
mann_whitney(wc_lyhike_narratiiv, wc_pikad_narratiiv, "WildChat lühike narratiiv", "WildChat pikad narratiiv")
