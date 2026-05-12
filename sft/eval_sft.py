import json
import re
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_boxed_answer(text):
    """Extract answer from \\boxed{} pattern."""
    patterns = [r'\\boxed\{([^}]*)\}', r'boxed\{([^}]*)\}']
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return None


def normalize_answer(ans):
    """Normalize answer string for comparison."""
    if ans is None:
        return None
    ans = ans.strip().lower().replace("\\", "").replace("$", "").replace(" ", "")
    return ans


def evaluate(model_path, valid_data_path, batch_size=4, max_new_tokens=4096):
    print(f"Loading model from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    # Load validation data
    samples = []
    with open(valid_data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    print(f"Evaluating on {len(samples)} samples...")

    correct = 0
    total = 0
    results = []

    for i in range(0, len(samples), batch_size):
        batch = samples[i:i + batch_size]
        prompts = []
        answers = []
        questions = []

        for sample in batch:
            messages = [
                {"role": "system", "content": ""},
                {"role": "user", "content": sample["question"]},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            prompts.append(prompt)
            answers.append(sample["answer"])
            questions.append(sample["question"])

        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for j, output_ids in enumerate(outputs):
            generated_text = tokenizer.decode(output_ids, skip_special_tokens=False)
            if "assistant" in generated_text:
                response = generated_text.split("assistant")[-1]
            else:
                response = generated_text

            pred_answer = extract_boxed_answer(response)
            pred_normalized = normalize_answer(pred_answer)
            gt_normalized = normalize_answer(answers[j])

            is_correct = pred_normalized == gt_normalized and pred_normalized is not None
            if is_correct:
                correct += 1
            total += 1

            results.append({
                "question": questions[j][:100],
                "ground_truth": answers[j],
                "predicted": pred_answer,
                "correct": is_correct,
            })

    accuracy = correct / total if total > 0 else 0
    print(f"\n{'='*50}")
    print(f"Validation Accuracy: {accuracy:.4f} ({correct}/{total})")
    print(f"{'='*50}")

    # Show some examples
    print("\n--- Sample Results ---")
    for r in results[:10]:
        status = "CORRECT" if r["correct"] else "WRONG"
        print(f"  [{status}] Q: {r['question']}...")
        print(f"         GT: {r['ground_truth']} | Pred: {r['predicted']}")

    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SFT model on validation set")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--valid_data", type=str, default="valid_1000.jsonl", help="Path to validation data")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for evaluation")
    parser.add_argument("--max_new_tokens", type=int, default=4096, help="Max new tokens to generate")
    args = parser.parse_args()

    evaluate(args.model_path, args.valid_data, args.batch_size, args.max_new_tokens)
