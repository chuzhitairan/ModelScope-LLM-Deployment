from transformers import TextStreamer, AutoTokenizer, AutoModelForCausalLM

model_name = "./Qwen-7B-Chat"
# model_name = "./chatglm3-6b"

prompt = "请说出以下两句话区别在哪里？ 1、冬天：能穿多少穿多少 2、夏天：能穿多少穿多少"
# prompt = "他知道我知道你知道他不知道吗？ 这句话里，到底谁不知道"

# 加载 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True
)

# 加载模型实例
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    torch_dtype="auto" # 自动选择精度
).eval()

# 处理输入并开始生成流式输出
inputs = tokenizer(prompt, return_tensors="pt").input_ids
streamer = TextStreamer(tokenizer)
outputs = model.generate(inputs, streamer=streamer, max_new_tokens=300)