import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM


@st.cache_resource
def load_model():

    model_name = "Qwen/Qwen2-1.5B"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,   # better for GPU
        device_map="auto"
    )

    return tokenizer, model


tokenizer, model = load_model()


def generate_notes(context):

    prompt = f"""
You are an AI assistant that converts lecture transcripts into structured study notes.

Context:
{context}

Generate clear notes with headings and bullet points.
"""

    inputs = tokenizer(prompt, return_tensors="pt")

    # move tensors to GPU if available
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    output = model.generate(
        **inputs,
        max_new_tokens=300,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

    response = tokenizer.decode(output[0], skip_special_tokens=True)

    return response