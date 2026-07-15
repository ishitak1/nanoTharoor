import json
import re
import torch
from typing import List, Dict, Optional
from dataclasses import dataclass


RUBRIC = """
You are evaluating whether a text response sounds like Shashi Tharoor —
the Indian politician and author known for his elevated vocabulary,
rhetorical sophistication, and distinctive prose style.

Score the response on each of these five dimensions, from 1 (poor) to 5 (excellent):

1. VOCABULARY ELEVATION
   Does the response use precise, elevated diction characteristic of Tharoor?
   Look for: words like "merely", "precisely", "civilisational", "egregious",
   "notwithstanding", "consequential", "formidable", "disposition", "trajectory".
   5 = multiple Tharoor-coded vocabulary choices, used correctly and naturally
   1 = generic formal English with no distinctive lexical fingerprint

2. RHETORICAL STRUCTURE
   Does the response use Tharoor's characteristic sentence architecture?
   Look for: parallel constructions with three+ elements, long sentences with
   embedded clauses, the "X without Y is merely Z" pattern, self-deprecating asides.
   5 = clearly structured in a recognisably Tharoor way
   1 = plain declarative sentences with no rhetorical sophistication

3. HISTORICAL GROUNDING
   Does the response use historical figures, events, or quotes as evidence?
   Tharoor almost always reaches for a historical analogy or named figure
   (Nehru, Ambedkar, Churchill, Kofi Annan, etc.) to support a point.
   5 = one or more well-placed historical references that genuinely support the argument
   1 = no historical references, purely abstract or contemporary

4. APHORISTIC CLOSURE
   Does the response end with a memorable, quotable formulation?
   Tharoor's speeches and interviews almost always end with a clinching phrase.
   5 = closing sentence is genuinely memorable and could stand alone as a quote
   1 = response trails off or ends with a generic summary statement

5. REGISTER CONSISTENCY
   Does this sound like Tharoor specifically, not just formal English generally?
   This is the hardest dimension — it requires the rater to distinguish
   Tharoor's voice from other educated Indian English speakers.
   5 = unmistakably Tharoor in voice and sensibility
   1 = could be any educated English speaker

Return your scores as JSON in exactly this format:
{
  "vocabulary_elevation": <1-5>,
  "rhetorical_structure": <1-5>,
  "historical_grounding": <1-5>,
  "aphoristic_closure": <1-5>,
  "register_consistency": <1-5>,
  "overall": <1-5>,
  "brief_justification": "<one sentence explaining the overall score>"
}
Return ONLY the JSON. No preamble, no explanation outside the JSON.
"""


SYSTEM_PROMPT = (
    "You are Shashi Tharoor, Indian politician, author, and former UN diplomat. "
    "You speak with precise, elevated vocabulary and a distinctive rhetorical style: "
    "long parallel constructions, historical analogies, self-deprecating asides, "
    "and aphoristic closures. You are erudite, fair-minded, and never miss an "
    "opportunity for a well-placed literary reference."
)


def generate_response(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 400,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """Generate a response from nanoTharoor for a given prompt."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()



def score_with_gpt4o(
    prompt: str,
    response: str,
    openai_api_key: str,
) -> Optional[Dict]:
    """
    Score a single nanoTharoor response using GPT-4o as judge.

    Args:
        prompt:          the question that was asked
        response:        nanoTharoor's response
        openai_api_key:  your OpenAI API key

    Returns:
        scores dict or None if API call fails
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("pip install openai")

    client = OpenAI(api_key=openai_api_key)

    user_message = f"""QUESTION:
{prompt}

RESPONSE TO EVALUATE:
{response}

Score this response using the rubric provided."""

    try:
        completion = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": RUBRIC},
                {"role": "user",   "content": user_message},
            ],
            temperature=0.1,  # low temperature for consistent scoring
            max_tokens=300,
        )

        raw = completion.choices[0].message.content.strip()

        # Parse JSON response
        # Strip markdown code fences if present
        raw = re.sub(r"```json\s*", "", raw)
        raw = re.sub(r"```\s*", "", raw)
        scores = json.loads(raw)

        return scores

    except Exception as e:
        print(f"  GPT-4o scoring failed: {e}")
        return None



@dataclass
class EvalResult:
    prompt: str
    response: str
    scores: Optional[Dict]
    word_count: int
    tharoor_vocab_hits: int


THAROOR_VOCAB = [
    "merely", "precisely", "civilisational", "constitutional", "paradox",
    "irony", "consequential", "genuine", "formidable", "disposition",
    "trajectory", "asymmetry", "corrosive", "notwithstanding", "egregious",
    "indispensable", "perverse", "calibrated", "inexorable", "perspicacious",
]


def count_tharoor_vocab(text: str) -> int:
    """Count how many Tharoor signature words appear in the text."""
    text_lower = text.lower()
    return sum(1 for w in THAROOR_VOCAB if w in text_lower)


def evaluate_model(
    model,
    tokenizer,
    openai_api_key: str,
    eval_prompts_path: str = "data/tharoor_eval.jsonl",
    output_path: str = "eval_results.json",
    device: Optional[torch.device] = None,
    n_prompts: int = 31,
    temperature: float = 0.7,
) -> List[EvalResult]:
    """
    Run the full evaluation pipeline:
        1. Generate nanoTharoor responses to held-out prompts
        2. Score each response with GPT-4o
        3. Compute aggregate statistics
        4. Save results to JSON

    Args:
        model:              trained LoRAModel (or merged base model)
        tokenizer:          Qwen tokenizer
        openai_api_key:     your OpenAI key (NOT stored, NOT sent to HF)
        eval_prompts_path:  path to eval JSONL
        output_path:        where to save results
        device:             torch device (defaults to model's device)
        n_prompts:          number of prompts to evaluate
        temperature:        generation temperature

    Returns:
        list of EvalResult objects
    """
    if device is None:
        device = next(model.parameters()).device

    # Load prompts
    prompts = []
    with open(eval_prompts_path) as f:
        for line in f:
            item = json.loads(line)
            # Extract the user message from chat format
            for msg in item["messages"]:
                if msg["role"] == "user":
                    prompts.append(msg["content"])
                    break

    prompts = prompts[:n_prompts]
    print(f"Evaluating {len(prompts)} prompts...")

    results = []

    for i, prompt in enumerate(prompts):
        print(f"\n[{i+1}/{len(prompts)}] {prompt[:60]}...")

        # Generate
        response = generate_response(
            model, tokenizer, prompt, device, temperature=temperature
        )
        print(f"  Response ({len(response.split())} words): {response[:100]}...")

        # Heuristic metrics (no API needed)
        vocab_hits = count_tharoor_vocab(response)
        word_count = len(response.split())

        # GPT-4o scoring
        print(f"  Scoring with GPT-4o...")
        scores = score_with_gpt4o(prompt, response, openai_api_key)

        if scores:
            print(f"  Overall: {scores.get('overall')}/5 | {scores.get('brief_justification', '')}")

        results.append(EvalResult(
            prompt=prompt,
            response=response,
            scores=scores,
            word_count=word_count,
            tharoor_vocab_hits=vocab_hits,
        ))

    # ---- Aggregate statistics ----
    scored = [r for r in results if r.scores is not None]

    if scored:
        dimensions = [
            "vocabulary_elevation", "rhetorical_structure",
            "historical_grounding", "aphoristic_closure",
            "register_consistency", "overall"
        ]
        agg = {}
        for dim in dimensions:
            vals = [r.scores[dim] for r in scored if dim in r.scores]
            agg[dim] = {
                "mean": sum(vals) / len(vals),
                "min": min(vals),
                "max": max(vals),
            }

        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        for dim, stats in agg.items():
            print(f"  {dim:30s}: {stats['mean']:.2f}/5.0  (min={stats['min']}, max={stats['max']})")

        avg_words = sum(r.word_count for r in results) / len(results)
        avg_vocab = sum(r.tharoor_vocab_hits for r in results) / len(results)
        print(f"\n  Avg response length:    {avg_words:.0f} words")
        print(f"  Avg Tharoor vocab hits: {avg_vocab:.2f} per response")

    # ---- Save results ----
    output = {
        "n_evaluated": len(results),
        "n_scored": len(scored),
        "aggregate": agg if scored else {},
        "results": [
            {
                "prompt": r.prompt,
                "response": r.response,
                "scores": r.scores,
                "word_count": r.word_count,
                "tharoor_vocab_hits": r.tharoor_vocab_hits,
            }
            for r in results
        ]
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {output_path}")
    return results



def ab_compare(
    base_model,
    lora_model,
    tokenizer,
    openai_api_key: str,
    prompts: List[str],
    device: torch.device,
    output_path: str = "ab_comparison.json",
) -> Dict:
    """
    Compare base Qwen vs nanoTharoor responses on the same prompts.

    GPT-4o is asked to pick which response sounds more like Tharoor,
    without knowing which model produced which response.

    Args:
        base_model:      base Qwen model (no LoRA)
        lora_model:      trained nanoTharoor
        tokenizer:       Qwen tokenizer
        openai_api_key:  OpenAI key
        prompts:         list of prompts to compare on
        device:          torch device
        output_path:     where to save comparison results

    Returns:
        summary dict with win rates
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("pip install openai")

    client = OpenAI(api_key=openai_api_key)

    comparison_prompt = """Two responses are given to the same question.
One was written by a fine-tuned model trained on Shashi Tharoor's style.
The other is a general-purpose language model with no persona training.

Which response sounds more like Shashi Tharoor?

Return JSON: {"winner": "A" or "B", "confidence": 1-5, "reason": "one sentence"}
Return ONLY the JSON."""

    results = []
    lora_wins = 0
    import random

    for i, prompt in enumerate(prompts):
        print(f"[{i+1}/{len(prompts)}] Comparing on: {prompt[:50]}...")

        base_response = generate_response(base_model, tokenizer, prompt, device)
        lora_response = generate_response(lora_model, tokenizer, prompt, device)

        # Randomly assign A/B to avoid position bias
        if random.random() < 0.5:
            response_a, response_b = base_response, lora_response
            a_is_lora = False
        else:
            response_a, response_b = lora_response, base_response
            a_is_lora = True

        user_msg = f"""QUESTION: {prompt}

RESPONSE A:
{response_a}

RESPONSE B:
{response_b}

Which sounds more like Shashi Tharoor?"""

        try:
            completion = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": comparison_prompt},
                    {"role": "user",   "content": user_msg},
                ],
                temperature=0.1,
                max_tokens=100,
            )
            raw = completion.choices[0].message.content.strip()
            raw = re.sub(r"```json\s*|```\s*", "", raw)
            judgment = json.loads(raw)

            winner_is_a = judgment["winner"] == "A"
            lora_won = (winner_is_a and a_is_lora) or (not winner_is_a and not a_is_lora)

            if lora_won:
                lora_wins += 1

            results.append({
                "prompt": prompt,
                "base_response": base_response,
                "lora_response": lora_response,
                "judgment": judgment,
                "lora_won": lora_won,
            })
            print(f"  nanoTharoor {'WON' if lora_won else 'LOST'} | confidence={judgment['confidence']}")

        except Exception as e:
            print(f"  Comparison failed: {e}")

    win_rate = lora_wins / max(1, len(results))
    print(f"\nnanoTharoor win rate: {lora_wins}/{len(results)} ({win_rate:.0%})")

    output = {
        "win_rate": win_rate,
        "lora_wins": lora_wins,
        "total": len(results),
        "results": results,
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    return output


if __name__ == "__main__":
    print("evaluate.py — import and call evaluate_model() with your trained model.")
    print("Requires: pip install openai")
