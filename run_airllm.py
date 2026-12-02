import torch
from airllm import AutoModel

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

model_id = input("Hugging Face model id or local path (e.g. meta-llama/Llama-3.1-8B-Instruct): ").strip()
comp = input("Compression [4bit / 8bit / none] (default none): ").strip().lower() or "none"
max_new = int(input("Max new tokens (default 128): ").strip() or "128")

kwargs = {} if comp == "none" else {"compression": comp}
model = AutoModel.from_pretrained(model_id, **kwargs)
print("Model loaded. Type 'exit' to quit.")

device = "cuda" if torch.cuda.is_available() else "cpu"
while True:
    prompt = input("\nYou: ")
    if prompt.strip().lower() in ("exit", "quit"):
        break
    tokens = model.tokenizer([prompt], return_tensors="pt", truncation=True, max_length=512)
    out = model.generate(
        tokens["input_ids"].to(device),
        max_new_tokens=max_new,
        use_cache=True,
        return_dict_in_generate=True,
    )
    print("AI:", model.tokenizer.decode(out.sequences[0], skip_special_tokens=True))
