# rag_pgvector/evaluate.py
import json
from datetime import datetime

import anthropic
from fastembed import TextEmbedding
from retrieval import agentic_rag

client = anthropic.Anthropic()
model  = TextEmbedding("BAAI/bge-small-en-v1.5")

TEST_QUESTIONS = [
    "What is the evaluator-optimizer workflow and when should you use it?",
    "When should you use workflows versus agents?",
    "What are the risks of agentic systems and how does Anthropic recommend mitigating them?",
    "How does Anthropic define an agent?",
    "What is the role of tools in agentic systems?",
    "What is prompt chaining and when is it useful?",
    "What are the three core principles Anthropic recommends for building effective agents?",
    "What is parallelisation in the context of agentic systems?",
    "What is the orchestrator-workers workflow and when is it used?",
    "What makes coding agents and customer support good use cases for AI agents?"
]

GROUND_TRUTHS = [
    "In the evaluator-optimizer workflow one LLM call generates a response while another provides evaluation and feedback in a loop. It is effective when there are clear evaluation criteria and when iterative refinement provides measurable value, such as literary translation or complex search tasks requiring multiple rounds.",
    "Workflows offer predictability and consistency for well-defined tasks with predefined code paths. Agents are better when flexibility and model-driven decision-making are needed at scale, specifically for open-ended problems where it is difficult to predict the required number of steps.",
    "Agentic systems have higher costs and the potential for compounding errors. Anthropic recommends extensive testing in sandboxed environments, appropriate guardrails, and maintaining simplicity in agent design.",
    "Anthropic defines agents as systems where LLMs dynamically direct their own processes and tool usage, maintaining control over how they accomplish tasks, as opposed to workflows where LLMs are orchestrated through predefined code paths.",
    "Tools enable Claude to interact with external services and APIs. Agents are typically LLMs using tools based on environmental feedback in a loop, so designing toolsets and their documentation clearly and thoughtfully is crucial.",
    "Prompt chaining decomposes a task into a sequence of steps where each LLM call processes the output of the previous one. It is ideal when a task can be cleanly decomposed into fixed subtasks, trading latency for higher accuracy by making each LLM call an easier task.",
    "The three core principles are: maintain simplicity in the agent's design, prioritize transparency by explicitly showing the agent's planning steps, and carefully craft the agent-computer interface through thorough tool documentation and testing.",
    "Parallelization allows LLMs to work simultaneously on a task with outputs aggregated programmatically. It has two variations: sectioning, which breaks a task into independent parallel subtasks, and voting, which runs the same task multiple times to get diverse outputs for higher confidence.",
    "In the orchestrator-workers workflow a central LLM dynamically breaks down tasks, delegates them to worker LLMs, and synthesizes their results. It is suited for complex tasks where subtasks cannot be predicted in advance, such as coding tasks that require changes to multiple files.",
    "Coding agents work well because solutions are verifiable through automated tests, agents can iterate using test results as feedback, and the problem space is well-defined. Customer support works well because it combines conversation with tool integration, can pull customer data, handle actions programmatically, and success is clearly measurable."
]


def score(question: str, answer: str, context: str, ground_truth: str) -> dict:
    """Ask Claude to score all four RAG metrics in one call."""
    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=256,
        messages=[{"role": "user", "content": f"""Score the RAG output below on four metrics.
Reply with ONLY a JSON object — no markdown, no explanation, no code fences.

Question: {question}
Ground truth: {ground_truth}
Retrieved context: {context[:1500]}
Generated answer: {answer}

Metrics (each 0.0 – 1.0):
- faithfulness: is every claim in the answer supported by the context?
- answer_relevancy: does the answer directly address the question?
- context_precision: is the retrieved context relevant to the question?
- context_recall: does the context contain the information needed to match the ground truth?

Reply format:
{{"faithfulness": 0.0, "answer_relevancy": 0.0, "context_precision": 0.0, "context_recall": 0.0}}"""}]
    )
    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())


def run_evaluation():
    print("Running agentic RAG evaluation on 10 test questions...\n")

    all_scores = {"faithfulness": [], "answer_relevancy": [],
                  "context_precision": [], "context_recall": []}
    rows = []

    for i, (question, ground_truth) in enumerate(zip(TEST_QUESTIONS, GROUND_TRUTHS), 1):
        print(f"[{i}/10] {question[:70]}...")

        answer, context = agentic_rag(question, model, max_iterations=3)

        if not context:
            print("  No results — skipping\n")
            continue

        scores = score(question, answer, context, ground_truth)

        for metric, value in scores.items():
            all_scores[metric].append(value)

        print(f"  faithfulness={scores['faithfulness']:.2f}  "
              f"relevancy={scores['answer_relevancy']:.2f}  "
              f"precision={scores['context_precision']:.2f}  "
              f"recall={scores['context_recall']:.2f}")

        rows.append({
            "question":          question,
            "answer":            answer,
            "faithfulness":      scores["faithfulness"],
            "answer_relevancy":  scores["answer_relevancy"],
            "context_precision": scores["context_precision"],
            "context_recall":    scores["context_recall"],
        })

    # ── Averages ──────────────────────────────────────────
    averages = {k: round(sum(v) / len(v), 3) for k, v in all_scores.items() if v}

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    for metric, value in averages.items():
        print(f"  {metric:<22} {value:.3f}")
    print("=" * 50)

    output = {
        "timestamp":        datetime.now().isoformat(),
        "retrieval_method": "agentic_rag_hybrid_bm25_rrf",
        "n_questions":      len(rows),
        "averages":         averages,
        "per_question":     rows,
    }
    with open("ragas_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nResults saved to ragas_results.json")


if __name__ == "__main__":
    run_evaluation()
