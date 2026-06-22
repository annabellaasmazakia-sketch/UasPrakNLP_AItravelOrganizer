import os
from dotenv import load_dotenv

load_dotenv()

from langsmith import Client
from src.graph import travel_graph

client = Client()

DATASET_NAME = "travel-optimizer-eval"

TEST_CASES = [
    {
        "user_input": "Saya mau ke Bandung 3 hari dengan budget 1.000.000 rupiah, suka kuliner dan alam.",
        "reference": {"destination": "Bandung", "min_budget": 1000000},
    },
    {
        "user_input": "Liburan ke Yogyakarta 2 hari, budget 500.000 rupiah, suka budaya dan sejarah.",
        "reference": {"destination": "Yogyakarta", "min_budget": 500000},
    },
    {
        "user_input": "Saya ingin ke Bali selama 4 hari, budget 3.000.000 rupiah, suka pantai dan kuliner.",
        "reference": {"destination": "Bali", "min_budget": 3000000},
    },
    {
        "user_input": "Mau ke Jakarta 1 hari, budget 200.000 rupiah, suka kuliner murah.",
        "reference": {"destination": "Jakarta", "min_budget": 200000},
    },
    {
        "user_input": "Liburan keluarga ke Surabaya 2 hari, budget 1.500.000 rupiah, suka taman hiburan dan kuliner.",
        "reference": {"destination": "Surabaya", "min_budget": 1500000},
    },
]


def create_dataset_if_not_exists():
    existing = list(client.list_datasets(dataset_name=DATASET_NAME))
    if existing:
        return existing[0]

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Skenario uji untuk AI Travel Optimizer (UAS NLP)",
    )
    for case in TEST_CASES:
        client.create_example(
            inputs={"user_input": case["user_input"]},
            outputs={"reference": case["reference"]},
            dataset_id=dataset.id,
        )
    return dataset


def budget_compliance_evaluator(run, example) -> dict:
    outputs = run.outputs or {}
    budget = outputs.get("budget_total", 0)
    estimated = outputs.get("estimated_cost", 0)

    if budget == 0:
        return {"key": "budget_compliance", "score": 0}

    within_budget = estimated <= budget * 1.10
    return {
        "key": "budget_compliance",
        "score": 1 if within_budget else 0,
        "comment": f"Estimasi: Rp{estimated:,.0f} vs Budget: Rp{budget:,.0f}",
    }


def itinerary_completeness_evaluator(run, example) -> dict:
    outputs = run.outputs or {}
    itinerary = outputs.get("itinerary", {})
    days = itinerary.get("days", []) if isinstance(itinerary, dict) else []

    has_activities = False
    for d in days:
        if d.get("activities"):
            has_activities = True
            break

    score = 1 if has_activities else 0
    return {
        "key": "itinerary_completeness",
        "score": score,
        "comment": f"Memiliki {len(days)} hari dengan aktivitas" if has_activities else "Tidak memiliki aktivitas",
    }


def run_evaluation():
    dataset = create_dataset_if_not_exists()

    def target(inputs: dict) -> dict:
        return travel_graph.invoke({"user_input": inputs["user_input"]})

    results = client.evaluate(
        target,
        data=dataset.name,
        evaluators=[budget_compliance_evaluator, itinerary_completeness_evaluator],
        experiment_prefix="travel-optimizer",
    )
    print("Evaluasi selesai. Lihat hasil lengkap di LangSmith dashboard.")

    summary = {
        "total": 0,
        "budget_ok": 0,
        "complete": 0,
    }
    for r in results:
        summary["total"] += 1
        for eval_result in getattr(r, "evaluation_results", []):
            if eval_result.key == "budget_compliance" and eval_result.score == 1:
                summary["budget_ok"] += 1
            if eval_result.key == "itinerary_completeness" and eval_result.score == 1:
                summary["complete"] += 1

    print(f"Ringkasan: {summary['total']} skenario, "
          f"{summary['budget_ok']} sesuai budget, "
          f"{summary['complete']} memiliki itinerary lengkap.")
    return results


if __name__ == "__main__":
    run_evaluation()
