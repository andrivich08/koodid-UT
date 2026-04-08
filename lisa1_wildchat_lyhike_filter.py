# ================================================================
# LISA 1: WILDCHATI LÜHIKESTE SESSIOONIDE FILTREERIMINE
#
# Filtreerib WildChat-1M ja WildChat-4.8M (failid 0-9) andmestikud.
# Kasutab nelja järjestikust filtrit:
#   1. Keel ja kood
#   2. Heuristiline regex ülesandeskoor
#   3. spaCy lingvistiline filter
#   4. Claude Haiku Batch API binaarne klassifikaator
#
# Nõutud teegid: pandas, re, spacy, anthropic, huggingface_hub, tqdm
# spaCy mudel: python -m spacy download en_core_web_sm
# ================================================================

import pandas as pd
import re
import spacy
import anthropic
import time
from tqdm import tqdm
from huggingface_hub import hf_hub_download

# ================================================================
# KONFIGURATSIOON
# ================================================================

API_KEY           = "SINU_ANTHROPIC_API_VÕTI"
REPO_1M           = "allenai/WildChat-1M"
REPO_48M          = "allenai/WildChat-4.8M"
FILES_48M         = range(0, 10)      # train-00000 kuni train-00009
TASK_RATIO_LIMIT  = 0.30              # regex filtri piir
SPACY_RATIO_LIMIT = 0.40             # spaCy filtri piir
MAX_PROMPTS_SPACY = 5                # mitu prompti spaCy vaatab

# Claude Haiku klassifikaatori süsteemprompt
SYSTEM_PROMPT = """You are a strict binary classifier. Answer only YES or NO, nothing else.

Does this text contain personal content about the user's own real life — the kind of content a person might write about in a personal diary?

Answer YES if the content is about:
- the user's own relationships, family, friendships, or romantic life
- the user's own health, body, or mental state
- the user's own daily life, routines, work, school, or home
- the user's own feelings, struggles, memories, or personal experiences
- real events that happened to the user personally

Answer NO if the content is primarily:
- a task with no personal life content (write this, translate this, calculate this)
- general knowledge questions unrelated to the user's own life
- fiction, roleplay, or hypothetical scenarios
- professional or academic work with no personal dimension

If personal life content is present alongside a task request, answer YES."""

# ================================================================
# SESSIOONI EHITAMINE PARQUET FAILIST
# ================================================================

def build_sessions(parquet_file):
    raw = pd.read_parquet(parquet_file)
    sessions = []
    for _, row in tqdm(raw.iterrows(), total=len(raw), desc="Ehitan sessioone"):
        conv = row.get("conversation", [])
        if not conv:
            continue
        session_id = row.get("conversation_hash", row.get("conversation_id", ""))
        language   = row.get("language", "")
        user_turns = [t.get("content", "").strip() for t in conv if t.get("role") == "user"]
        if not user_turns:
            continue
        sessions.append({
            "session_id": session_id,
            "language":   language,
            "user_turns": "|||".join(user_turns),
            "n_turns":    len(user_turns),
        })
    del raw
    return pd.DataFrame(sessions)

# ================================================================
# FILTER 1 — KEEL JA KOOD
# ================================================================

CODE_PATTERNS = [
    r'\bimport\s+\w+', r'\bfrom\s+\w+\s+import\b', r'\b#include\b',
    r'\bdef\s+\w+\s*\(', r'\bclass\s+\w+[\s:(]', r'\bfunction\s*\w*\s*\(',
    r'\bconst\s+\w+\s*=', r'\bvar\s+\w+\s*=', r'\blet\s+\w+\s*=',
    r'```[\w]*\n', r'\bSELECT\b.{0,50}\bFROM\b',
    r'\bpublic\s+static\s+void\b', r'<\?php', r'\bpackage\s+\w+;',
]

def has_code(text):
    if not isinstance(text, str):
        return False
    for p in CODE_PATTERNS:
        if re.search(p, text, flags=re.IGNORECASE):
            return True
    if (text.count('{') + text.count('}') + text.count('def ') + text.count('return ')) > 5:
        return True
    return False

def filter_language_and_code(df):
    before = len(df)
    df = df[df["language"].str.lower().str.strip() == "english"].copy()
    df = df[~df["user_turns"].apply(has_code)].copy()
    print(f"Keel + kood: {before} → {len(df)}")
    return df

# ================================================================
# FILTER 2 — HEURISTILINE REGEX ÜLESANDESKOOR
# Iga prompti hinnatakse 0-3 skaalal. Sessioon eemaldatakse
# kui üle TASK_RATIO_LIMIT osakaalul on skoor >= 0.4
# ================================================================

def score_prompt(text):
    if not isinstance(text, str) or not text.strip():
        return 0.0
    t = text.lower().strip()
    n = len(t.split())
    s = 0.0
    patterns = [
        (1.0, [r'\btranslate\b', r'\bin (french|spanish|german|chinese|japanese|russian|arabic)\b']),
        (1.0, [r'\byou (will|are|must|should) (act|behave|respond|generate)\b', r'\bmidjourney\b']),
        (0.9, [r'\bcitation[s]?\b', r'\bthesis\b', r'\bdissertation\b']),
        (0.9, [r'\bact as (a|an)\b', r'\bpretend (you are|to be)\b']),
        (0.8, [r'\bsummar(ize|ise|y)\b', r'\bstudy guide\b']),
        (0.8, [r'^write (a|an|me|the|my)\b', r'^create (a|an|me|the)\b']),
        (0.8, [r'\brewrite\b', r'\bparaphrase\b', r'\bedit (this|the|my)\b']),
        (0.8, [r'\bsolve\b', r'\bcalculate\b', r'\bequation\b']),
        (0.8, [r'\bplease (write|create|generate|translate|explain|summarize|fix|edit)\b']),
        (0.6, [r'\blist (of|me|the|some)\b', r'\btop \d+\b']),
    ]
    for score_val, plist in patterns:
        if any(re.search(p, t) for p in plist):
            s += score_val
            break
    url_count = len(re.findall(r'https?://\S+|www\.\S+', t))
    if url_count > 0:
        s += 0.8 * min(url_count, 2)
    if n < 10:
        s += 0.4
    elif n < 20:
        s += 0.2
    return round(min(s, 3.0), 3)

def session_task_ratio(user_turns_str, threshold=0.4):
    if not isinstance(user_turns_str, str):
        return 1.0
    prompts = [p.strip() for p in user_turns_str.split("|||") if p.strip()]
    if not prompts:
        return 1.0
    scores = [score_prompt(p) for p in prompts]
    return round(sum(1 for s in scores if s >= threshold) / len(prompts), 4)

def filter_regex(df):
    before = len(df)
    tqdm.pandas()
    df["task_ratio"] = df["user_turns"].progress_apply(session_task_ratio)
    df = df[df["task_ratio"] < TASK_RATIO_LIMIT].copy()
    print(f"Regex ülesandeskoor: {before} → {len(df)}")
    return df

# ================================================================
# FILTER 3 — SPACY LINGVISTILINE FILTER
# Mõõdab imperatiivlausete, esimese isiku ja minevikuvormide osakaalu.
# Sessioonid kõrge "ülesande" skooriga eemaldatakse.
# ================================================================

def spacy_score_prompt(text, nlp):
    if not isinstance(text, str) or not text.strip():
        return 0.0
    doc    = nlp(text[:500])
    tokens = [t for t in doc if not t.is_punct and not t.is_space]
    sents  = list(doc.sents)
    n_tok  = len(tokens) + 1
    n_sent = len(sents) + 1
    imp_ratio  = sum(1 for s in sents if s and list(s)[0].pos_ == "VERB" and list(s)[0].dep_ == "ROOT") / n_sent
    fp         = {"i", "me", "my", "myself", "mine", "we", "our", "us", "ourselves"}
    fp_ratio   = sum(1 for t in tokens if t.text.lower() in fp) / n_tok
    past_ratio = sum(1 for t in tokens if t.pos_ == "VERB" and t.tag_ in ("VBD", "VBN")) / n_tok
    return round(0.45 * imp_ratio + 0.35 * (1 - min(fp_ratio * 10, 1.0)) + 0.20 * (1 - min(past_ratio * 10, 1.0)), 4)

def session_spacy_ratio(user_turns_str, nlp, threshold=0.5):
    if not isinstance(user_turns_str, str):
        return 1.0
    prompts = [p.strip() for p in user_turns_str.split("|||") if p.strip()]
    if not prompts:
        return 1.0
    if len(prompts) > MAX_PROMPTS_SPACY:
        step    = len(prompts) // (MAX_PROMPTS_SPACY - 2)
        indices = sorted(set([0] + list(range(step, len(prompts) - 1, step)) + [len(prompts) - 1]))[:MAX_PROMPTS_SPACY]
        prompts = [prompts[i] for i in indices]
    scores = [spacy_score_prompt(p, nlp) for p in prompts]
    return round(sum(1 for s in scores if s >= threshold) / len(scores), 4)

def filter_spacy(df, nlp):
    before = len(df)
    tqdm.pandas()
    df["spacy_ratio"] = df["user_turns"].progress_apply(lambda x: session_spacy_ratio(x, nlp))
    df = df[df["spacy_ratio"] < SPACY_RATIO_LIMIT].copy()
    print(f"spaCy lingvistiline: {before} → {len(df)}")
    return df

# ================================================================
# FILTER 4 — CLAUDE HAIKU BATCH API
# Saadab sessioonid (kuni 3 prompti) Claude Haiku mudelile,
# mis otsustab kas sisu on päriselu isikliku iseloomuga.
# ================================================================

def prepare_text(user_turns_str):
    prompts = [p.strip() for p in str(user_turns_str).split("|||") if p.strip()]
    if not prompts:
        return None
    sampled = prompts if len(prompts) <= 3 else [prompts[0], prompts[len(prompts)//2], prompts[-1]]
    return "\n---\n".join(sampled)[:1500]

def filter_claude_batch(df, client):
    before  = len(df)
    indices = df.index.tolist()
    requests = [
        {"custom_id": str(idx), "params": {
            "model": "claude-haiku-4-5-20251001",
            "max_tokens": 10,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prepare_text(df.at[idx, "user_turns"])}]
        }}
        for idx in indices if prepare_text(df.at[idx, "user_turns"])
    ]
    print(f"Saadan {len(requests)} päringut Claude Batch API-le...")
    batch = client.messages.batches.create(requests=requests)
    print(f"Batch ID: {batch.id} — ootan...")
    while True:
        status = client.messages.batches.retrieve(batch.id)
        print(f"  {status.processing_status} | {status.request_counts.succeeded}/{len(requests)}")
        if status.processing_status == "ended":
            break
        time.sleep(30)
    labels = {}
    for result in client.messages.batches.results(batch.id):
        idx = int(result.custom_id)
        if result.result.type == "succeeded":
            answer = result.result.message.content[0].text.strip().upper()
            labels[idx] = answer if answer in ("YES", "NO") else "NO"
        else:
            labels[idx] = "NO"
    df["claude_label"] = df.index.map(labels).fillna("NO")
    df = df[df["claude_label"] == "YES"].copy()
    print(f"Claude Batch filter: {before} → {len(df)}")
    return df

# ================================================================
# DUPLIKAATIDE EEMALDAMINE
# Eemaldab 4.8M sessioonid, mis kattuvad 1M korpusega
# ================================================================

def remove_duplicates(df_1m, df_48m):
    texts_1m = set(df_1m["user_turns"].tolist())
    before   = len(df_48m)
    df_48m   = df_48m[~df_48m["user_turns"].isin(texts_1m)].copy()
    print(f"Duplikaadid eemaldatud: {before} → {len(df_48m)}")
    return df_48m

# ================================================================
# MAIN — PIPELINE MÕLEMA ANDMESTIKU JAOKS
# ================================================================

if __name__ == "__main__":
    tqdm.pandas()
    nlp    = spacy.load("en_core_web_sm")
    client = anthropic.Anthropic(api_key=API_KEY)

    # --- WildChat-1M ---
    print("\n===== WILDCHAT-1M =====")
    local_1m = hf_hub_download(repo_id=REPO_1M, filename="data/train.parquet", repo_type="dataset")
    df_1m = build_sessions(local_1m)
    df_1m = filter_language_and_code(df_1m)
    df_1m = filter_regex(df_1m)
    df_1m = filter_spacy(df_1m, nlp)
    df_1m = filter_claude_batch(df_1m, client)
    df_1m.to_csv("wildchat_1m_final.csv", index=False)
    print(f"1M lõplik: {len(df_1m)} sessiooni → wildchat_1m_final.csv")

    # --- WildChat-4.8M, failid 0-9 ---
    print("\n===== WILDCHAT-4.8M (failid 0-9) =====")
    all_48m = []
    for file_num in FILES_48M:
        fname = f"train-{file_num:05d}-of-00086.parquet"
        print(f"\nTöötlen: {fname}")
        local = hf_hub_download(repo_id=REPO_48M, filename=f"data/{fname}", repo_type="dataset")
        df    = build_sessions(local)
        df    = filter_language_and_code(df)
        df    = filter_regex(df)
        df    = filter_spacy(df, nlp)
        df    = filter_claude_batch(df, client)
        all_48m.append(df)

    df_48m = pd.concat(all_48m, ignore_index=True)
    df_48m = remove_duplicates(df_1m, df_48m)
    df_48m.to_csv("wildchat_48m_0_9_final.csv", index=False)
    print(f"4.8M (0-9) lõplik: {len(df_48m)} sessiooni → wildchat_48m_0_9_final.csv")

    # --- Ühendamine ---
    df_combined = pd.concat([df_1m, df_48m], ignore_index=True).drop_duplicates(subset=["user_turns"])
    df_combined.to_csv("wildchat_lyhike_combined.csv", index=False)
    print(f"\nLõplik ühendatud korpus: {len(df_combined)} sessiooni → wildchat_lyhike_combined.csv")
