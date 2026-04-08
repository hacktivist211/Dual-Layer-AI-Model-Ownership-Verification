'''import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

model_id = "openai-community/gpt2-large"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id).to("cpu")
streamer = TextStreamer(tokenizer, skip_prompt=True)

print("Ready. Type 'exit' to quit.")

while True:
    user_input = input("\nYou: ")
    if user_input.lower() == 'exit':
        break

    inputs = tokenizer(user_input, return_tensors="pt").to("cpu")
    
    print("GPT-2: ", end="")
    with torch.inference_mode():
        model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=100,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.8,
            pad_token_id=tokenizer.eos_token_id,
            no_repeat_ngram_size=3
        )'''
        
'''
from transformers import GPT2LMHeadModel
model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
for name, param in model.named_parameters():
    print(name, param.shape)'''


import torch
from PIL import Image
import numpy as np
from transformers import AutoProcessor, AutoModelForImageTextToText

model_id = "google/gemma-4-E4B-it"

# Use Auto classes, but ensure the library is updated
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, 
    torch_dtype=torch.bfloat16, 
    device_map="auto"
)

print("Model loaded. Type 'exit' to quit.")

# Create a dummy blank image for text-only chat
dummy_image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))

while True:
    user_input = input("You: ")
    if user_input.lower() == 'exit':
        break
    
    # VLMs require the image and text to be processed together
    # Note: 'prompt' is the standard keyword for Gemma/PaliGemma text inputs
    inputs = processor(text=user_input, images=dummy_image, return_tensors="pt").to(model.device)
    
    # Generate
    output = model.generate(**inputs, max_new_tokens=200)
    
    # Decode only the NEW tokens (omitting the prompt/prefix)
    prompt_length = inputs.input_ids.shape[1]
    response = processor.decode(output[0][prompt_length:], skip_special_tokens=True)
    
    print(f"Model: {response}")