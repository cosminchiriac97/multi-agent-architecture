"""
Intent Classifier: TF-IDF + LogisticRegression vs LLM

Decides which agent handles a user query:
  analyst          — complex data questions (aggregations, comparisons, SQL)
  orchestrator     — document search/retrieval (invoices, contracts, reports)
  financial_advisor — investment and financial advice
"""
import time
from pathlib import Path
from skillab.prompts import PromptRegistry

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_ROUTER_PROMPT = PromptRegistry(str(_PROMPTS_DIR)).get("intent_router").prompt

# ── Training Data ─────────────────────────────────────────────────────────────

TRAIN = [
    # analyst — intrebari complexe care necesita calcule, JOIN-uri, agregari
    ("care e totalul facturilor emise în Q4 2023?", "analyst"),
    ("compară cheltuielile din 2023 cu 2024", "analyst"),
    ("câte contracte au fost semnate luna aceasta?", "analyst"),
    ("care client a generat cele mai mari venituri?", "analyst"),
    ("suma medie a facturilor pe furnizor", "analyst"),
    ("câte achiziții directe sunt peste 100000 RON?", "analyst"),
    ("top 5 furnizori după valoarea contractelor", "analyst"),
    ("evoluția lunară a facturilor în 2024", "analyst"),
    ("care e diferența între bugetat și realizat?", "analyst"),
    ("câte anunțuri de inițiere au rămas fără contract?", "analyst"),
    ("raport venituri vs cheltuieli pe trimestre", "analyst"),
    ("distribuția valorilor contractuale pe categorii", "analyst"),
    ("câți clienți activi au facturi neachitate?", "analyst"),
    ("media zilelor de plată per client", "analyst"),
    ("valoarea totală a achizițiilor directe din 2024", "analyst"),
    ("care departament a cheltuit cel mai mult?", "analyst"),
    ("număr de contracte expirate în ultimele 6 luni", "analyst"),
    ("analiza facturilor restante pe vechime", "analyst"),
    ("cât reprezintă TVA-ul din totalul facturilor?", "analyst"),
    ("câte facturi a emis fiecare furnizor în 2024?", "analyst"),

    # orchestrator — cautare si extragere din documente (RAG)
    ("ce scrie în contractul cu TechSoft?", "orchestrator"),
    ("găsește factura 0009 de la SecureIT", "orchestrator"),
    ("ce clauze de penalizare are contractul 002?", "orchestrator"),
    ("arată-mi termenii de plată din contractul CloudNet", "orchestrator"),
    ("ce produse sunt menționate în factura 0004?", "orchestrator"),
    ("caută documentele care menționează DataPro", "orchestrator"),
    ("ce prevede contractul 003 despre reziliere?", "orchestrator"),
    ("informații despre clientul WebDev Plus", "orchestrator"),
    ("detalii despre factura din aprilie 2024", "orchestrator"),
    ("ce scrie în raportul Q1 2024?", "orchestrator"),
    ("găsește toate documentele legate de CloudNet", "orchestrator"),
    ("care sunt condițiile din contractul cu SecureIT?", "orchestrator"),
    ("ce sumă apare pe factura 0006?", "orchestrator"),
    ("adresa și datele de contact ale clientului TechSoft", "orchestrator"),
    ("conținutul raportului Q4 2023", "orchestrator"),
    ("ce servicii sunt în factura 0007 de la WebDev?", "orchestrator"),
    ("menționează contractul 001 garanții?", "orchestrator"),
    ("caută facturi emise de SecureIT", "orchestrator"),
    ("detalii contract DataPro din 2024", "orchestrator"),
    ("ce documente avem despre client_cloudnet?", "orchestrator"),

    # financial_advisor — sfaturi investitii, piete financiare
    ("merită să cumpăr ETF-uri acum?", "financial_advisor"),
    ("explică-mi ce e un P/E ratio", "financial_advisor"),
    ("cum îmi diversific portofoliul?", "financial_advisor"),
    ("care e diferența între acțiuni și obligațiuni?", "financial_advisor"),
    ("bitcoin sau gold ca hedge împotriva inflației?", "financial_advisor"),
    ("cum funcționează Pilonul III de pensii?", "financial_advisor"),
    ("ce impozit plătesc pe câștiguri la bursă în România?", "financial_advisor"),
    ("recomandare fonduri mutuale pentru risc moderat", "financial_advisor"),
    ("ce e un REIT și cum investesc în el?", "financial_advisor"),
    ("diferența dintre ETF activ și pasiv", "financial_advisor"),
    ("cum calculez randamentul unui depozit bancar?", "financial_advisor"),
    ("ce înseamnă diversificare geografică?", "financial_advisor"),
    ("cum afectează dobânzile prețul obligațiunilor?", "financial_advisor"),
    ("explică RSI și MACD pentru analiza tehnică", "financial_advisor"),
    ("care e fondul de urgență recomandat?", "financial_advisor"),
    ("ce e un EV/EBITDA și când e util?", "financial_advisor"),
    ("cum funcționează un IPO?", "financial_advisor"),
    ("ce riscuri are investiția în criptomonede?", "financial_advisor"),
    ("portofoliu pentru orizont de 10 ani", "financial_advisor"),
    ("când e momentul potrivit să vând o acțiune?", "financial_advisor"),
]

TEST = [
    # analyst
    ("care e valoarea medie a unui contract?", "analyst"),
    ("câte facturi au fost emise în 2024?", "analyst"),
    ("top 3 clienți după număr de facturi", "analyst"),
    ("suma totală a facturilor neachitate", "analyst"),
    ("evoluția contractelor noi pe ani", "analyst"),
    # orchestrator
    ("ce conține factura 0002 de la SecureIT?", "orchestrator"),
    ("termenii contractului cu DataPro", "orchestrator"),
    ("găsește documentele despre TechSoft", "orchestrator"),
    ("ce scrie în raportul Q4?", "orchestrator"),
    ("informații din contractul 001", "orchestrator"),
    # financial_advisor
    ("cum investesc în S&P 500 din România?", "financial_advisor"),
    ("ce e un dividend și cum se impozitează?", "financial_advisor"),
    ("risc vs randament — explică-mi", "financial_advisor"),
    ("ce e MiFID II?", "financial_advisor"),
    ("portofoliu conservator pentru pensie", "financial_advisor"),
]

# ── Sklearn Classifier ────────────────────────────────────────────────────────

class SklearnIntentClassifier:
    def __init__(self):
        from sklearn.pipeline import Pipeline
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=5.0)),
        ])
        texts, labels = zip(*TRAIN)
        self.pipeline.fit(texts, labels)

    def predict(self, query: str) -> tuple[str, float, float]:
        """Returns (label, confidence, latency_ms)"""
        t0 = time.perf_counter()
        label = self.pipeline.predict([query])[0]
        confidence = self.pipeline.predict_proba([query]).max()
        ms = (time.perf_counter() - t0) * 1000
        return label, confidence, ms


# ── LLM Classifier ───────────────────────────────────────────────────────────



def _estimate_cost(prompt_tokens: int, output_tokens: int, model: str) -> float:
    pricing = {
        "gpt-4-turbo":      (0.01,    0.03),
        "gpt-4o":           (0.0025,  0.01),
        "claude":           (0.003,   0.015),
        "gemini-1.5-pro":   (0.00125, 0.005),
        "gemini-2.0-flash": (0.0001,  0.0004),
    }
    rate_in, rate_out = next(
        (v for k, v in pricing.items() if k in model.lower()),
        (0.01, 0.03),
    )
    return (prompt_tokens * rate_in + output_tokens * rate_out) / 1000


class LLMIntentClassifier:
    VALID_LABELS = {"analyst", "orchestrator", "financial_advisor"}

    def __init__(self, llm=None):
        if llm is None:
            from skillab.llm import get_llm
            llm = get_llm()
        self.llm = llm
        self.model = llm.model

    def predict(self, query: str) -> tuple[str, float, float]:
        """Returns (label, cost_usd, latency_ms)"""
        messages = [
            {"role": "system", "content": _ROUTER_PROMPT},
            {"role": "user", "content": query},
        ]
        t0 = time.perf_counter()
        raw = self.llm.generate_sync(messages).strip().lower()
        ms = (time.perf_counter() - t0) * 1000

        label = raw if raw in self.VALID_LABELS else "unknown"
        prompt_tokens = int((len(_ROUTER_PROMPT.split()) + len(query.split())) * 1.3)
        cost = _estimate_cost(prompt_tokens, output_tokens=3, model=self.model)
        return label, cost, ms


# ── Benchmark ─────────────────────────────────────────────────────────────────

def compare(llm=None):
    """Run benchmark: sklearn vs LLM on TEST set. Pass an LLM instance or auto-detect."""
    print("\n" + "=" * 100)
    print("  INTENT CLASSIFIER BENCHMARK — sklearn (TF-IDF + LR) vs LLM")
    print("=" * 100)

    print("\nAntrenare sklearn...", end=" ", flush=True)
    sk = SklearnIntentClassifier()
    print("gata.")

    llm_clf = None
    try:
        print("Conectare LLM...", end=" ", flush=True)
        llm_clf = LLMIntentClassifier(llm=llm)
        print(f"gata. (model: {llm_clf.model})")
    except Exception as e:
        print(f"indisponibil — {e}")

    header = "{:<48} {:<16} {:<14} {:<16} {:<8} {:<10} {:<10}"
    print()
    print(header.format("Query", "True label", "Sklearn", "LLM", "SK ms", "LLM ms", "Cost $"))
    print("-" * 124)

    sk_correct = sk_total_ms = 0
    llm_correct = llm_total_ms = llm_total_cost = 0

    for query, true_label in TEST:
        sk_label, sk_conf, sk_ms = sk.predict(query)
        sk_total_ms += sk_ms
        sk_correct += int(sk_label == true_label)

        if llm_clf:
            llm_label, llm_cost, llm_ms = llm_clf.predict(query)
            llm_correct += int(llm_label == true_label)
            llm_total_ms += llm_ms
            llm_total_cost += llm_cost
            llm_str      = llm_label + ("" if llm_label == true_label else " ✗")
            llm_ms_str   = f"{llm_ms:.0f}"
            llm_cost_str = f"{llm_cost:.4f}"
        else:
            llm_str = llm_ms_str = llm_cost_str = "N/A"

        q = query[:46] + ".." if len(query) > 46 else query
        sk_str = sk_label + ("" if sk_label == true_label else " ✗")
        print(header.format(q, true_label, sk_str, llm_str, f"{sk_ms:.2f}", llm_ms_str, llm_cost_str))

    n = len(TEST)
    print("\n" + "=" * 100)
    print(f"  SKLEARN  Accuracy: {sk_correct}/{n} ({sk_correct/n*100:.0f}%)  |  "
          f"Avg latency: {sk_total_ms/n:.2f} ms  |  Cost: $0.0000")
    if llm_clf:
        speedup = (llm_total_ms / sk_total_ms) if sk_total_ms > 0 else float("inf")
        print(f"  LLM      Accuracy: {llm_correct}/{n} ({llm_correct/n*100:.0f}%)  |  "
              f"Avg latency: {llm_total_ms/n:.0f} ms  |  Cost: ${llm_total_cost:.4f} total")
        print(f"\n  Sklearn este de {speedup:.0f}x mai rapid si ${llm_total_cost:.4f} mai ieftin pe acest test set.")
    print("=" * 100 + "\n")
