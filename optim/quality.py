import json
import random
import re
import sys

import requests

from optim.bench import OLLAMA, MODELS, unload

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
LETTERS = "ABCD"


def load_questions(path="optim/questions.json"):
    with open(path) as f:
        questions = json.load(f)
    rng = random.Random(SEED)  # fixed seed -> same shuffle every run
    for q in questions:
        choices = [q["answer"]] + q["distractors"]
        rng.shuffle(choices)
        q["choices"] = choices
        q["correct"] = LETTERS[choices.index(q["answer"])]
    return questions


def build_prompt(q):
    options = "\n".join(f"{l}) {c}" for l, c in zip(LETTERS, q["choices"]))
    return (f"Question: {q['question']}\n{options}\n"
            "Answer with only the letter of the correct option.\nAnswer:")


def ask(model, prompt):
    r = requests.post(
        f"{OLLAMA}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False,
              "options": {"num_predict": 5, "temperature": 0}},
        timeout=120,
    )
    r.raise_for_status()
    raw = r.json()["response"].strip()
    match = re.search(r"\b([ABCD])\b", raw.upper())
    return (match.group(1) if match else None), raw


def main():
    questions = load_questions()
    picks = {}      # model -> list of letters chosen
    results = {}

    for model in MODELS:
        print(f"\n=== {model} ===", flush=True)
        chosen, correct, invalid = [], 0, 0
        for i, q in enumerate(questions, 1):
            letter, raw = ask(model, build_prompt(q))
            chosen.append(letter)
            if letter is None:
                invalid += 1
                mark = f"?? (said: {raw!r})"
            elif letter == q["correct"]:
                correct += 1
                mark = "ok"
            else:
                mark = f"WRONG (picked {letter}, answer {q['correct']})"
            print(f"  Q{i:02d}: {mark}", flush=True)

        picks[model] = chosen
        results[model] = {
            "accuracy": round(correct / len(questions), 3),
            "correct": correct,
            "invalid": invalid,
            "total": len(questions),
        }
        print(f"  accuracy: {results[model]['accuracy']:.0%}", flush=True)
        unload(model)

    a, b = MODELS
    agree = sum(x == y for x, y in zip(picks[a], picks[b]))
    results["agreement"] = round(agree / len(questions), 3)
    print(f"\nq8 vs q4 picked the same answer on {agree}/{len(questions)} questions")

    with open(f"optim/quality_seed{SEED}.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved optim/quality_seed{SEED}.json")


if __name__ == "__main__":
    main()