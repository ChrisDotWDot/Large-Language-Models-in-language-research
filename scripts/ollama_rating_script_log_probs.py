import csv
import time
import math
import re
from openai import OpenAI, APIConnectionError

# ================= CONFIGURATION =================
# Reasoning models need room to think!
MODEL_NAME = "qwen3:32b"  
INPUT_FILE = "100_item_ranking.txt"
OUTPUT_FILE = "llm_ratings_reasoning.csv"
MAX_TOKENS = 1500  # Increased significantly for <think> blocks
# =================================================

client = OpenAI(
    base_url='http://localhost:11434/v1',
    api_key='ollama',
)

def get_reasoning_rating(expression):
    # The EXACT prompt
    prompt = f"""Could you please rate the concreteness of the following multi-word expression on a scale from 1 to 5, where 1 means very abstract and 5 means very concrete? Examples of words that would get a rating of 1 are essentialness, although, and hope. Examples of words that would get a rating of 5 are bat, frangipane, and blackbird. The expression is: {expression}. Only answer a number from 1 to 5. Please limit your answer to numbers."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS, 
            temperature=0,      
            logprobs=True,      
            top_logprobs=20     
        )

        if not response.choices:
            return None, "No Response"

        choice = response.choices[0]
        # Full text (Thinking + Answer)
        full_text = choice.message.content
        logprobs_content = choice.logprobs.content
        
        # ==========================================================
        # LOGIC: SCAN FOR THE ANSWER *AFTER* THE </think> TAG
        # ==========================================================
        
        target_token_data = None
        accumulated_text = ""
        inside_thinking = False
        found_closing_tag = False
        
        # Check if the model actually used think tags
        if "<think>" in full_text:
            inside_thinking = True
        else:
            # If no think tags, just behave normally
            found_closing_tag = True 

        for token_data in logprobs_content:
            token_str = token_data.token
            accumulated_text += token_str
            
            # Detect end of thinking
            if "</think>" in accumulated_text and inside_thinking:
                inside_thinking = False
                found_closing_tag = True
                continue # Skip the tag itself
            
            # If we are NOT thinking, look for the number
            if not inside_thinking and found_closing_tag:
                # Look for a digit 1-5 in this token
                if re.search(r'[1-5]', token_str):
                    target_token_data = token_data
                    break # Found the first number after thinking!

        # Fallback: If logic failed (e.g. tags malformed), grab the LAST number token
        if not target_token_data:
            for token_data in reversed(logprobs_content):
                if re.search(r'[1-5]', token_data.token):
                    target_token_data = token_data
                    break
        
        if not target_token_data:
             return None, f"No number found. Text end: '{full_text[-50:]}'"

        # ==========================================================
        # CALCULATION (Weighted Average)
        # ==========================================================
        raw_candidates = {'1': 0.0, '2': 0.0, '3': 0.0, '4': 0.0, '5': 0.0}
        
        for item in target_token_data.top_logprobs:
            t_clean = item.token.strip()
            if t_clean in raw_candidates:
                raw_candidates[t_clean] += math.exp(item.logprob)

        total_mass = sum(raw_candidates.values())
        
        # If mass is low, the model might have been saying "The rating is..." (where "The" is the token)
        if total_mass < 0.05:
            # Try to recover: assumes the winner is the token we found, but we can't do weighted avg
            return {
                'winner': target_token_data.token.strip(),
                'score': float(target_token_data.token.strip()),
                'mass': total_mass,
                'details': "Low Mass - Direct Hit Only"
            }, None

        weighted_sum = 0.0
        details = []
        
        for r in ['1', '2', '3', '4', '5']:
            p = raw_candidates[r]
            if p > 0:
                norm_p = p / total_mass
                weighted_sum += int(r) * norm_p
                details.append(f"{r}={norm_p:.2f}")

        winner = max(raw_candidates, key=raw_candidates.get)

        return {
            'winner': winner,
            'score': weighted_sum,
            'mass': total_mass,
            'details': " | ".join(details)
        }, None

    except Exception as e:
        return None, str(e)

def main():
    print(f"Starting Analysis using {MODEL_NAME} (Reasoning Mode)...")
    print(f"Max Tokens: {MAX_TOKENS} (Allowing time to think)")
    
    expressions = []
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            line = f.readline()
            f.seek(0)
            dialect = 'excel-tab' if '\t' in line else 'excel'
            reader = csv.DictReader(f, dialect=dialect)
            reader.fieldnames = [x.strip() for x in reader.fieldnames]
            for row in reader:
                if row.get('Expression'):
                    expressions.append(row)
    except FileNotFoundError:
        print("Input file not found.")
        return

    results = []
    
    for i, item in enumerate(expressions):
        expr = item['Expression']
        print(f"[{i+1}/{len(expressions)}] '{expr}'", end=" ", flush=True)
        
        # Timing the response (Reasoning models are slower)
        start_t = time.time()
        data, error = get_reasoning_rating(expr)
        duration = time.time() - start_t
        
        if data:
            print(f"→ Score: {data['score']:.3f} (Time: {duration:.1f}s)")
            results.append({
                'Expression': expr,
                'Human_Mean': item.get('Mean_Rating', ''),
                'LLM_Score': round(data['score'], 5),
                'LLM_Winner': data['winner'],
                'Prob_Distribution': data['details']
            })
        else:
            print(f"→ Failed: {error}")
            results.append({'Expression': expr, 'LLM_Score': 'NA', 'Prob_Distribution': error})

    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as f:
        keys = ['Expression', 'Human_Mean', 'LLM_Score', 'LLM_Winner', 'Prob_Distribution']
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"\nDone. Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()