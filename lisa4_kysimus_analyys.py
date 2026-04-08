# ================================================================
# LISA 4: KÜSIMUSLIKKUSE ANALÜÜS
#
# Mõõdab küsimuslausete osakaalu Kaggle ja WildChat lühikese
# korpuse tekstides ning võrdleb metakognitiivset skoori
# küsimuslikkuse gruppide lõikes.
#
# Sisendfailid:
#   - kaggle_filtered.csv
#   - wildchat_combined_loetav.txt (sessioonid loetavas vormis)
#   - scores_kaggle_all_chunks_combined.json (Kaggle Pool 1 skoorid)
#   - scores_journal_gpt_all.json (Kaggle Pool 2 skoorid)
#   - metacognition_scores_all_chunks_verified.json (WildChat Pool 1)
#   - metacognition_scores_all_chunks__1_.json (WildChat Pool 2)
#
# Väljundfail: kysimus_analyys.csv
#
# Nõutud teegid: pandas, re, spacy, json
# ================================================================

import re
import json
import pandas as pd
import spacy

nlp = spacy.load("en_core_web_sm")

# ================================================================
# KÜSIMUSLIKKUSE ARVUTAMINE (SPACY)
#
# Iga lause klassifitseeritakse küsimuseks kui:
#   1. Lause lõpeb küsimärgiga
#   2. Lause algab wh-sõnaga (what, why, how, when, where, who, which)
#   3. Lause algab abiverbiga (is, are, can, do, does jne)
#
# Küsimuslikkus = küsimuslausete arv / lausete koguarv
# ================================================================

def question_ratio_spacy(text):
    if not isinstance(text, str) or not text.strip():
        return 0.0
    text  = text.replace("|||", " ").strip()[:3000]
    doc   = nlp(text)
    total = 0
    questions = 0
    for sent in doc.sents:
        if not any(t.dep_ == "ROOT" for t in sent):
            continue
        total += 1
        sent_text = sent.text.strip()
        is_q = False
        if sent_text.endswith("?"):
            is_q = True
        else:
            first = sent[0]
            if first.tag_ in {"WDT", "WP", "WP$", "WRB"}:
                is_q = True
            elif first.pos_ == "AUX" or first.lemma_.lower() in {
                "do", "does", "did", "is", "are", "was", "were",
                "can", "could", "will", "would", "should", "have", "has", "had"
            }:
                is_q = True
        if is_q:
            questions += 1
    return questions / total if total > 0 else 0.0

# ================================================================
# LAADIMINE — KAGGLE
# ================================================================

kaggle_df    = pd.read_csv("kaggle_filtered.csv")
kaggle_texts = kaggle_df["text"].tolist()

with open("scores_kaggle_all_chunks_combined.json") as f:
    k1_scores = json.load(f)
with open("scores_journal_gpt_all.json") as f:
    k2_scores = json.load(f)

kaggle_scores = k1_scores + k2_scores
print(f"Kaggle: {len(kaggle_texts)} kirjet | Skoorid: {len(kaggle_scores)}")

# ================================================================
# LAADIMINE — WILDCHAT LÜHIKE
# ================================================================

def parse_sessions(filepath):
    with open(filepath, encoding="utf-8") as f:
        content = f.read()
    sessions = []
    blocks  = re.split(r'\r?\nSessioon \d+\r?\n', content)
    numbers = re.findall(r'Sessioon (\d+)', content)
    for num, block in zip(numbers, blocks[1:]):
        sessions.append({"id": int(num), "text": block.strip()})
    return sessions

wildchat = parse_sessions("wildchat_combined_loetav.txt")

with open("metacognition_scores_all_chunks_verified.json") as f:
    wc1_scores = json.load(f)["results"]
with open("metacognition_scores_all_chunks__1_.json") as f:
    wc2_scores = json.load(f)["scores"]

wildchat_scores = wc1_scores + wc2_scores
wildchat = wildchat[:len(wildchat_scores)]
print(f"WildChat lühike: {len(wildchat)} sessiooni | Skoorid: {len(wildchat_scores)}")

# ================================================================
# KÜSIMUSLIKKUSE ARVUTAMINE JA REKORDITE EHITAMINE
# ================================================================

print("\nArvutan küsimuslikkust Kaggle jaoks...")
kaggle_records = []
for i, (text, score) in enumerate(zip(kaggle_texts, kaggle_scores)):
    if i % 200 == 0:
        print(f"  Kaggle {i}/{len(kaggle_texts)}")
    kaggle_records.append({
        "corpus":         "kaggle",
        "question_ratio": question_ratio_spacy(str(text)),
        "d1_explicit":    score["d1_explicit"],
        "d2_implicit":    score["d2_implicit"],
        "d2_total":       score["d2_total"]
    })

print("\nArvutan küsimuslikkust WildChat jaoks...")
wildchat_records = []
for i, (session, score) in enumerate(zip(wildchat, wildchat_scores)):
    if i % 100 == 0:
        print(f"  WildChat {i}/{len(wildchat)}")
    wildchat_records.append({
        "corpus":         "wildchat",
        "question_ratio": question_ratio_spacy(session["text"]),
        "d1_explicit":    score["d1_explicit"],
        "d2_implicit":    score["d2_implicit"],
        "d2_total":       score["d2_total"]
    })

df = pd.DataFrame(kaggle_records + wildchat_records)

# ================================================================
# ANALÜÜS — KOLM GRUPPI
# 0%        = puhas narratiiv
# 1-25%     = madal küsimuslikkus
# 25-100%   = kõrge küsimuslikkus
# ================================================================

df["group"] = pd.cut(
    df["question_ratio"],
    bins=[-0.01, 0.0, 0.25, 1.01],
    labels=["0% (puhas narratiiv)", "1-25% (madal)", "25-100% (kõrge)"]
)

print("\n=== KORPUSTE KESKMISED ===")
for corpus in ["kaggle", "wildchat"]:
    sub = df[df["corpus"] == corpus]
    print(f"  {corpus}: küsimuslikkus = {sub['question_ratio'].mean():.4f} | "
          f"meta per kirje = {sub['d2_total'].mean():.4f}")

print("\n=== KÜSIMUSLIKKUSE GRUPID — WILDCHAT ===")
wc = df[df["corpus"] == "wildchat"].copy()
for g in df["group"].cat.categories:
    sub = wc[wc["group"] == g]
    if len(sub) > 0:
        print(f"  {g}: N={len(sub)} ({len(sub)/len(wc)*100:.1f}%) | "
              f"meta = {sub['d2_total'].mean():.4f}")

print("\n=== KÜSIMUSLIKKUSE GRUPID — KAGGLE ===")
kg = df[df["corpus"] == "kaggle"].copy()
for g in df["group"].cat.categories:
    sub = kg[kg["group"] == g]
    if len(sub) > 0:
        print(f"  {g}: N={len(sub)} ({len(sub)/len(kg)*100:.1f}%) | "
              f"meta = {sub['d2_total'].mean():.4f}")

df.to_csv("kysimus_analyys.csv", index=False)
print("\nSalvestatud: kysimus_analyys.csv")
