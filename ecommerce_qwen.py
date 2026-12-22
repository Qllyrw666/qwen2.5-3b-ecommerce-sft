import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer


HERE = Path(__file__).resolve().parent
BASE_DIR = str(HERE / "models" / "Qwen2.5-3B-Instruct")
RUN_DIR = HERE / "runs" / "ecommerce_gpu"
SYSTEM = (
    "你是一名电商平台客服。仅依据给定的业务上下文回答。语气礼貌简洁，遇到体验问题先表示理解。"
    "缺少关键信息时说明限制并提出具体的下一步。不得编造状态、参数或政策，"
    "不得擅自承诺送达、退款、赔偿，也不得声称已代办操作。"
)


def user_message(context, question):
    return {"role": "user", "content": f"业务上下文：\n{context}\n\n用户问题：\n{question}"}


def to_chat(row):
    return {
        "prompt": [
            {"role": "system", "content": row["instruction"]},
            {"role": "user", "content": row["input"]},
        ],
        "completion": [{"role": "assistant", "content": row["output"]}],
    }


def load_base(model_dir, dtype):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=dtype, local_files_only=True, use_kernels=False
    )
    return model, tokenizer


def train(args):
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise SystemExit(f"训练目录已存在且非空，请用 --run-dir 另选：{args.run_dir}")
    set_seed(42)
    dataset = load_dataset(
        "json",
        data_files={part: str(HERE / f"ecommerce_{part}.jsonl") for part in ("train", "validation")},
    )
    dataset = dataset.map(to_chat, remove_columns=dataset["train"].column_names)
    model, tokenizer = load_base(args.model_dir, args.dtype)
    model.config.use_cache = False
    config = SFTConfig(
        output_dir=str(args.run_dir),
        use_cpu=args.device == "cpu",
        fp16=args.device == "cuda" and not args.bf16,
        bf16=args.bf16,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        optim="adamw_torch",
        max_grad_norm=0.3,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        max_length=384,
        completion_only_loss=True,
        eos_token=tokenizer.eos_token,
        packing=False,
        activation_checkpointing=False,
        dataloader_pin_memory=args.device == "cuda",
        dataloader_num_workers=0,
        eval_strategy="epoch",
        prediction_loss_only=True,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=5,
        report_to="none",
        seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.1, bias="none",
            task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"],
        ),
    )
    result = trainer.train()
    trainer.save_metrics("train", result.metrics)
    trainer.save_model(str(args.run_dir / "adapter"))
    trainer.save_state()


@torch.inference_mode()
def generate(model, tokenizer, messages, max_new_tokens):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    output = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def compare(model, tokenizer, case, max_new_tokens):
    prompt = [
        {"role": "system", "content": SYSTEM},
        user_message(case["context"], case["input"]),
    ]
    with model.disable_adapter():
        base = generate(model, tokenizer, prompt, max_new_tokens)
    tuned = generate(model, tokenizer, prompt, max_new_tokens)
    result = {**case, "base_answer": base, "lora_answer": tuned}
    if "follow_up" in case:
        follow = case["follow_up"]
        new_message = user_message(follow["context"], follow["input"])
        baseline_history = [*prompt, {"role": "assistant", "content": base}, new_message]
        tuned_history = [*prompt, {"role": "assistant", "content": tuned}, new_message]
        with model.disable_adapter():
            next_base = generate(model, tokenizer, baseline_history, max_new_tokens)
        next_tuned = generate(model, tokenizer, tuned_history, max_new_tokens)
        result["follow_up"] = {**follow, "base_answer": next_base, "lora_answer": next_tuned}
    return result


def main():
    parser = argparse.ArgumentParser(description="电商客服 LoRA 训练与对照评测")
    parser.add_argument("mode", choices=["train", "evaluate", "ask"])
    parser.add_argument("--model-dir", default=BASE_DIR)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--adapter-dir", type=Path, help="用于评测或问答的 LoRA 目录")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--test-id", help="只运行一个评测用例，例如 PUBLIC_001")
    args = parser.parse_args()
    if min(args.epochs, args.max_new_tokens) < 1:
        parser.error("epochs 和 max-new-tokens 必须为正数。")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用。请启动 GPU Notebook 并检查 CUDA 版 PyTorch。")
    args.bf16 = args.device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    args.dtype = torch.bfloat16 if args.bf16 else torch.float32
    if args.mode == "train":
        train(args)
        return

    adapter = args.adapter_dir or args.run_dir / "adapter"
    if not (adapter / "adapter_config.json").is_file():
        parser.error(f"未找到电商适配器，请先训练：{adapter}")
    if args.mode == "evaluate":
        cases = json.loads((HERE / "ecommerce_acceptance.json").read_text(encoding="utf-8"))
        if args.test_id:
            cases = [case for case in cases if case["test_id"] == args.test_id]
            if not cases:
                parser.error(f"找不到用例：{args.test_id}")
    model, tokenizer = load_base(args.model_dir, args.dtype)
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.to(args.device)
    model.eval()

    if args.mode == "ask":
        print("请输入模拟业务上下文，空行结束：")
        lines = iter(input, "")
        context = "\n".join(lines).strip() or "未提供。"
        question = input("用户问题：").strip()
        if not question:
            parser.error("请填写用户问题。")
        result = compare(model, tokenizer, {"context": context, "input": question}, args.max_new_tokens)
        print(f"\n基座 + 相同提示词：\n{result['base_answer']}")
        print(f"\n电商 LoRA：\n{result['lora_answer']}")
        return

    tag = args.test_id or "all"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    path = args.run_dir / f"comparison_{tag}.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for case in cases:
            print(f"评测 {case['test_id']} {case['category']}", flush=True)
            result = compare(model, tokenizer, case, args.max_new_tokens)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
    print(f"对照结果：{path}")


if __name__ == "__main__":
    main()
