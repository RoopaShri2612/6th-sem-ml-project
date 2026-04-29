import random
import json
import os
import torch
from groq import Groq
from sentence_transformers import SentenceTransformer, util
from model import NeuralNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with open('intents.json', 'r', encoding='utf-8') as json_data:
    intents = json.load(json_data)

# Extract all patterns for Out-of-Distribution detection
all_patterns = []
for intent in intents['intents']:
    for pattern in intent['patterns']:
        all_patterns.append(pattern)

FILE = "data.pth"
data = torch.load(FILE, map_location=device) # Handle loading on CPU if trained on GPU

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
tags = data['tags']
model_state = data["model_state"]

model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval()

# Load sentence transformer model (will download if not present, but should be cached from train)
transformer = SentenceTransformer('all-MiniLM-L6-v2')

# Precompute embeddings for OOD detection
print("Precomputing pattern embeddings for OOD detection...", flush=True)
pattern_embeddings = transformer.encode(all_patterns)
print("Done.", flush=True)

# Define symptom-related intents
SYMPTOM_INTENTS = {"fever_symptoms", "headache_relief", "stomach_ache", "common_cold"}

# Global state for tracking symptoms in a session (simplified for local use)
active_symptoms = set()
last_user_message = ""

def reset_symptoms():
    global active_symptoms
    global last_user_message
    active_symptoms.clear()
    last_user_message = ""

def get_response(msg):
    global active_symptoms
    global last_user_message
    # Encode message into embedding
    embedding = transformer.encode(msg)
    
    # Reshape embedding to match expected input (1, input_size) and convert to tensor
    X = torch.from_numpy(embedding).float().unsqueeze(0).to(device)
    
    output = model(X)
    _, predicted = torch.max(output, dim=1)
    
    tag = tags[predicted.item()]
    
    probs = torch.softmax(output, dim=1)
    prob = probs[0][predicted.item()]
    
    # Cosine Similarity OOD Check
    cosine_scores = util.cos_sim(embedding, pattern_embeddings)
    max_sim = torch.max(cosine_scores).item()
    print(f"Predicted tag: {tag}, Probability: {prob.item():.4f}, Max Cosine Sim: {max_sim:.4f}", flush=True)
    
    if max_sim < 0.60:
        print("Query is Out-of-Distribution! Forcing fallback to Groq.", flush=True)
        prob = torch.tensor(0.0) # Override probability so local model is bypassed
    
    groq_api_key = os.environ.get("GROQ_API_KEY")
    
    # 1. Symptom Tracking (Lower threshold so sentences with "also" still get tracked)
    if prob.item() > 0.65 and tag in SYMPTOM_INTENTS:
        symptom_name = tag.replace("_symptoms", "").replace("_relief", "").replace("_", " ")
        if "also" not in msg.lower():
            active_symptoms.clear()
            active_symptoms.add(symptom_name)
        else:
            # If active_symptoms is empty but they used "also", retroactively add the last message
            if len(active_symptoms) == 0 and last_user_message != "":
                active_symptoms.add(last_user_message)
            active_symptoms.add(symptom_name)
    else:
        if "also" in msg.lower():
            # If it's an unrecognized symptom (like "drowsy" or "heart pain") but the user explicitly added it,
            # we track their raw input as a symptom!
            raw_symptom = msg.lower().replace("also", "").strip()
            
            # If active_symptoms is empty but they used "also", retroactively add the last message
            if len(active_symptoms) == 0 and last_user_message != "":
                active_symptoms.add(last_user_message)
                
            active_symptoms.add(raw_symptom)
        else:
            active_symptoms.clear()
            
    # Record the last user message for the next turn
    last_user_message = msg.lower()
        
    # 2. Multi-Symptom Groq Check
    if len(active_symptoms) > 1 and groq_api_key and "also" in msg.lower():
        symptoms_str = ", ".join(active_symptoms)
        try:
            client = Groq(api_key=groq_api_key)
            prompt = f"You are Aura, an AI Public Health Assistant. The user has reported experiencing the following combination of symptoms over the course of our conversation: {symptoms_str}. Please suggest a few possible diseases or conditions that could cause this combination of symptoms. Keep it brief (3-4 sentences) and remind them to consult a doctor."
            chat_completion = client.chat.completions.create(
                messages=[
                    {"role": "user", "content": prompt}
                ],
                model="llama-3.1-8b-instant",
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            print(f"Groq API Multi-Symptom Error: {e}", flush=True)
            return f"I see you have multiple symptoms ({symptoms_str}), but I am currently unable to analyze them together due to an API error. Please try again later."

    if prob.item() > 0.9995:
        for intent in intents['intents']:
            if tag == intent["intent"]:
                return random.choice(intent['responses'])
    
    # 4. Fallback to Groq if confidence is low (Out of scope queries)
    if groq_api_key:
        try:
            client = Groq(api_key=groq_api_key)
            
            # If the user has active symptoms but didn't trigger the multi-symptom block, include them in the context
            context = ""
            if len(active_symptoms) > 0:
                context = f" The user currently has the following symptoms: {', '.join(active_symptoms)}."
                
            prompt = f"You are Aura, an AI Public Health Assistant.{context} The user said: '{msg}'. Reply briefly and helpfully in 2-3 sentences. Note: Remind the user to consult a doctor if it sounds serious."
            chat_completion = client.chat.completions.create(
                messages=[
                    {"role": "user", "content": prompt}
                ],
                model="llama-3.1-8b-instant",
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            print(f"Groq API Error: {e}", flush=True)
            return "I'm sorry, I am having trouble connecting to my knowledge base right now. Please try again later."
            
    return "I do not understand... Could you try rephrasing your question or describing your symptoms more clearly?"
