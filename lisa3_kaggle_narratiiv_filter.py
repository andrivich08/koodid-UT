# ================================================================
# LISA 3: KAGGLE NARRATIIVNE FILTER
#
# Filtreerib Kaggle päevikukorpuse narratiivse võrdlusanalüüsi jaoks.
# Kolm sammu:
#   1. Küsimuslausete eemaldamine (spaCy) — alles jäävad ainult
#      kirjed kus küsimuslikkus = 0%
#   2. Claude Haiku Filter 1 — isikliku elu sisu kontroll
#   3. Claude Haiku Filter 2 — emotsionaalse kaalu kontroll
#
# Sisendfail: kaggle_filtered.csv (eelnevalt LLM-filtriga töödeldud)
# Väljundfail: kaggle_narratiiv_filtered.csv
#
# Nõutud teegid: pandas, spacy, anthropic, time
# ================================================================

import pandas as pd
import spacy
import anthropic
import time

API_KEY = "SINU_ANTHROPIC_API_VÕTI"

nlp = spacy.load("en_core_web_sm")

# ================================================================
# KLASSIFIKAATORITE SÜSTEEMPROMPTID
# Samad promptid mida kasutati WildChati filtreerimises
# ================================================================

PROMPT_1 = """You are a strict binary classifier. Answer only YES or NO, nothing else.

Is the user's message connected to their own real life, surroundings, or personal situation?

Answer YES if:
- The person describes real events, places, people, or objects from their own life
- The person mentions their own daily life, routines, environment, or circumstances
- The content is grounded in the person's real personal context

Answer NO if:
- The person requests a task to be done (writing, editing, translating, coding)
- The person asks general knowledge or factual questions not tied to their own life
- The person does roleplay, fiction, or hypotheticals
- The person asks for professional advice framed around a generic situation"""

PROMPT_2 = """You are a strict binary classifier. Answer only YES or NO, nothing else.

Does this text describe a real personal situation that the person is emotionally affected by?

Answer YES if:
- The person describes a real situation from their own life
- There is clear emotional weight — they care about this situation

Answer NO if:
- The person only asks for a task to be done
- There is no personal emotional investment
- The situation is hypothetical or fictional"""

# ================================================================
# SAMM 1 — KÜSIMUSLIKKUSE ARVUTAMINE JA FILTREERIMINE
# Eemaldab kõik kirjed millel on vähemalt üks küsilause.
# Kasutatakse sama spaCy meetodit mis küsimuslikkuse analüüsis.
# ================================================================

def question_ratio_spacy(text):
    if not isinstance(text, str) or not text.strip():
        return 0.0
    doc   = nlp(text[:3000])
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
                "can", "could", "will", "would", "should", "have", "has"
            }:
                is_q = True
        if is_q:
            questions += 1
    return questions / total if total > 0 else 0.0

# ================================================================
# SAMM 2 JA 3 — CLAUDE BATCH API FILTRID
# ================================================================

def run_batch(client, texts, system_prompt, prefix):
    chunk_size = 500
    chunks     = [texts[i:i+chunk_size] for i in range(0, len(texts), chunk_size)]
    all_labels = {}

    for chunk_num, chunk in enumerate(chunks):
        print(f"  Batch {chunk_num+1}/{len(chunks)} ({len(chunk)} päringut)...")
        requests = [
            {"custom_id": f"{prefix}_{i + chunk_num * chunk_size}",
             "params": {
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 10,
                "system": system_prompt,
                "messages": [{"role": "user", "content": str(chunk[i])[:1500]}]
             }}
            for i in range(len(chunk))
        ]
        for attempt in range(3):
            try:
                batch = client.messages.batches.create(requests=requests)
                print(f"  Batch ID: {batch.id}")
                break
            except Exception as e:
                print(f"  Viga ({attempt+1}/3): {e}")
                time.sleep(15)
        while True:
            try:
                status = client.messages.batches.retrieve(batch.id)
                print(f"  {status.processing_status} | {status.request_counts.succeeded}/{len(requests)}")
                if status.processing_status == "ended":
                    break
            except Exception as e:
                print(f"  Staatuse viga: {e}")
            time.sleep(30)
        for result in client.messages.batches.results(batch.id):
            idx = int(result.custom_id.split("_")[-1])
            if result.result.type == "succeeded":
                answer = result.result.message.content[0].text.strip().upper()
                all_labels[idx] = answer if answer in ("YES", "NO") else "NO"
            else:
                all_labels[idx] = "NO"

    return all_labels

# ================================================================
# MAIN
# ================================================================

if __name__ == "__main__":
    df = pd.read_csv("kaggle_filtered.csv")
    print(f"Sisend: {len(df)} kirjet")

    # Samm 1: küsimuslikkuse arvutamine ja filtreerimine
    print("\nSAMM 1 — küsimuslikkuse filter")
    print("Arvutan küsimuslikkust...")
    df["question_ratio"] = df["text"].apply(lambda t: question_ratio_spacy(str(t)))
    df_clean = df[df["question_ratio"] == 0].copy().reset_index(drop=True)
    print(f"Pärast küsimuslikkuse filtrit: {len(df_clean)}/{len(df)} kirjet alles")

    client = anthropic.Anthropic(api_key=API_KEY)

    # Samm 2: Filter 1 — isiklik elu
    print("\nSAMM 2 — Claude Filter 1 (isiklik elu)")
    labels_1 = run_batch(client, df_clean["text"].tolist(), PROMPT_1, "f1")
    df_clean["label_1"] = [labels_1.get(i, "NO") for i in range(len(df_clean))]
    df_f1 = df_clean[df_clean["label_1"] == "YES"].copy().reset_index(drop=True)
    print(f"Pärast Filter 1: {len(df_f1)}/{len(df_clean)}")

    # Samm 3: Filter 2 — emotsionaalne kaal
    print("\nSAMM 3 — Claude Filter 2 (emotsionaalne kaal)")
    labels_2 = run_batch(client, df_f1["text"].tolist(), PROMPT_2, "f2")
    df_f1["label_2"] = [labels_2.get(i, "NO") for i in range(len(df_f1))]
    df_final = df_f1[df_f1["label_2"] == "YES"].copy().reset_index(drop=True)
    print(f"Pärast Filter 2: {len(df_final)}/{len(df_f1)}")

    df_final.to_csv("kaggle_narratiiv_filtered.csv", index=False)
    words = sum(len(str(t).split()) for t in df_final["text"])

    print(f"\n=== KOKKUVÕTE ===")
    print(f"Algne kaggle_filtered.csv: {len(df)}")
    print(f"Pärast küsimuslikkuse eemaldamist (0%): {len(df_clean)}")
    print(f"Pärast Filter 1: {len(df_f1)}")
    print(f"Pärast Filter 2: {len(df_final)}")
    print(f"Sõnu lõplikus failis: {words}")
    print("Salvestatud: kaggle_narratiiv_filtered.csv")
