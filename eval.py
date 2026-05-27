from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from datasets import Dataset
from src.embedder import load_vector_store
from src.retriever import retrieve
from src.generator import generate

# ---------------------------------------------------------------------------
# Evaluation dataset
# ---------------------------------------------------------------------------
# ground_truth is needed for context_recall; omit it to skip that metric.

EVAL_SET = [
    {
        "question": "How many cards are in the starting deck?",
        "ground_truth": "Each player starts with a 10-card deck.",
    },
    {
        "question": "What happens when players tie for first place in combat?",
        "ground_truth": "No one wins. Tied players each receive the second reward.",
    },
    {
        "question": "When does the game end?",
        "ground_truth": "The game ends when any player reaches 10 or more Victory "\
            "Points, or the Conflict Deck is empty.",
    },
    {
        "question": "What is the requirement to send an Agent to Sietch Tabr?",
        "ground_truth": "You must have 2 or more Influence with the Fremen.",
    },
    {
        "question": "What is the Mentat and how do you get it?",
        "ground_truth": "The Mentat is a special freelance Agent. Pay 2 Solari "\
            "at the Mentat board space to add it to your Agents for one round. Return it in Phase 5: Recall.",
    },
    {
        "question": "How much strength does each troop contribute in combat?",
        "ground_truth": "Each troop in the Conflict is worth 2 strength.",
    },
]

def run_eval():
    store = load_vector_store()
    rows = []
    for item in EVAL_SET:
        scored = retrieve(item["question"], store)
        result = generate(item["question"], scored)
        rows.append({
            "question":     item["question"],
            "answer":       result["answer"],
            "contexts":     [d.page_content for d, _ in scored],
            "ground_truth": item["ground_truth"],
        })

    scores = evaluate(Dataset.from_list(rows),
                      metrics=[faithfulness, answer_relevancy, context_precision])
    df = scores.to_pandas()
    print(df.mean(numeric_only=True))

    # CI quality gate — fail build if faithfulness drops below threshold
    if df["faithfulness"].mean() < 0.85:
        raise SystemExit("FAIL: faithfulness below 0.85 threshold")
    
if __name__ == "__main__":
    run_eval()