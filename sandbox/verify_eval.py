import mlx.core as mx
import sys, time
sys.path.append("..")
from spike_llm.train.distill import load_config, create_student, load_teacher, evaluate
from spike_llm.data.wikitext import load_wikitext2

config = load_config("../configs/train/distill_poc.yaml")
student = create_student(config)
student.set_dtype(mx.bfloat16)
mx.eval(student.parameters())

max_length = config["model"]["ctx_len"] + 1
val_chunks = load_wikitext2("validation", max_length, config["data"]["tokenizer"])

print("Running Sequence-Mode validation speed test on 10 chunks...")
t0 = time.time()
val_loss = evaluate(student, val_chunks[:10])
dt = time.time() - t0

print(f"Completed! Loss: {val_loss:.4f} | Time taken for 10 chunks: {dt:.4f} seconds ({dt/10:.4f} s/chunk)")
