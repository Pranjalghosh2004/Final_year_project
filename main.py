import os
import sys

# Fallback to current dir if ffmpeg.exe was placed here
os.environ["PATH"] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ["PATH"]

import whisperx
import torch
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
import json
import numpy as np
import soundfile as sf
import re
from indic_transliteration import sanscript
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------
# 1. SETUP THE AI (LangChain & LM Studio)
# ---------------------------------------------------------
llm = ChatOpenAI(
    base_url="http://127.0.0.1:1234/v1",
    model="local-model",
    api_key="not-needed"
)

# Quick test of LM Studio connectivity
print("\n=== Testing LM Studio Connection ===")
try:
    test_response = llm.invoke("Say 'LM Studio is working' briefly")
    print(f"✓ LM Studio is online: {test_response.content[:100]}")
except Exception as e:
    print(f"✗ LM Studio connection failed: {e}")
    print("  Make sure LM Studio is running at http://127.0.0.1:1234")
print("=" * 40 + "\n")


meaning_template = """
You are an expert Bengali linguist.
I have extracted words and their consonants from a Bengali speech segment.
Here is the data for each word:
{batch_data}

TASK:
1. Provide a concise English meaning for each word.
2. Based purely on standard Bengali linguistics and spelling, tell me if each listed consonant is expected to be 'Short' or 'Long' (geminate/double consonant). Do NOT just say they are all short. Pay attention to words with geminates.
3. Provide a summary of the entire sentence.

OUTPUT FORMAT:
1. A human-readable analysis for each word.
2. A VALIDATION JSON block at the very end. This is CRITICAL for my metrics calculation.
The JSON must be a list of lists, where each inner list contains the EXPECTED standard linguistic labels ('Short' or 'Long') for that word's consonants in the exact order they are listed.

Example JSON format for two words (where the second word has a geminate consonant):
```json
[
  ["Short", "Short"], 
  ["Short", "Long"]
]
```
"""
meaning_prompt = PromptTemplate.from_template(meaning_template)
meaning_chain = meaning_prompt | llm

# ---------------------------------------------------------
# 1.5 EVALUATION & METRICS SETUP (Automated via LLM)
# ---------------------------------------------------------
y_true = []
y_pred = []
alignment_scores = []

# ---------------------------------------------------------
# 2. PROCESS THE AUDIO (WhisperX)
# ---------------------------------------------------------
device = "cpu" # Change to "cuda" if using a GPU
audio_file = "your_bengali_audio.wav" 

model = whisperx.load_model("large-v3", device)

def load_wav_mono_16k(path: str) -> np.ndarray:
    # soundfile can read WAV, OGG, FLAC, and other formats
    data, sr = sf.read(path, dtype='float32')
    
    # Convert to mono if stereo
    if len(data.shape) > 1:
        data = data.mean(axis=1)
    
    # Resample to 16kHz if needed
    if sr != 16000:
        from scipy.signal import resample_poly
        data = resample_poly(data, 16000, sr).astype(np.float32)
    
    return data.astype(np.float32)

audio = load_wav_mono_16k(audio_file)
# Transcribe using Bengali language model to prevent hallucinating English words
result = model.transcribe(audio, language="bn", task="transcribe")

# Transliterate the Bengali output to English (Latin) script so the alignment model can process it
for segment in result.get("segments", []):
    corrected_text = ""
    for char in segment.get("text", ""):
        code = ord(char)
        # Shift Devanagari to Bengali if Whisper hallucinated Hindi script
        if 0x0900 <= code <= 0x097F:
            corrected_text += chr(code + 0x0080)
        else:
            corrected_text += char
            
    # Now transliterate the Bengali string to Latin alphabet
    latin_text = sanscript.transliterate(corrected_text, sanscript.BENGALI, sanscript.ITRANS)
    segment["text"] = latin_text.lower()

print("\n--- Raw Whisper transcription (result['segments']) ---")
for seg in result.get("segments", []):
    # Collect alignment confidence if available
    if "avg_logprob" in seg:
        alignment_scores.append(np.exp(seg["avg_logprob"]))

print(json.dumps(result.get("segments", []), ensure_ascii=False, indent=2))

aligned_result = None
try:
    # Align using English characters
    model_a, metadata = whisperx.load_align_model(language_code="en", device=device)
    aligned_result = whisperx.align(
        result["segments"],
        model_a,
        metadata,
        audio,
        device,
        return_char_alignments=True,
    )
except Exception as e:
    print(f"\n[warn] Skipping alignment due to: {e}")
    aligned_result = {"segments": result["segments"]}

# ---------------------------------------------------------
# 3. THE AUTOMATION LOOP (Connecting them together)
# ---------------------------------------------------------
print("\n--- Starting Automated Analysis ---")



did_analyze = False

BENGALI_VOWELS = set("অআইঈউঊঋএঐওঔািীুূৃেৈোৌ")
BENGALI_CONSONANTS = set("কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়ৎংঃঁ")
ENGLISH_VOWELS = set("aeiou")

def _is_letter(ch: str) -> bool:
    ch = (ch or "").strip()
    if not ch: return False
    return ch in BENGALI_VOWELS or ch in BENGALI_CONSONANTS or bool(re.fullmatch(r"[A-Za-z]", ch))

def _is_vowel(ch: str) -> bool:
    ch = (ch or "").strip()
    return ch in BENGALI_VOWELS or (bool(re.fullmatch(r"[A-Za-z]", ch)) and ch.lower() in ENGLISH_VOWELS)

def _is_consonant(ch: str) -> bool:
    ch = (ch or "").strip()
    return ch in BENGALI_CONSONANTS or (bool(re.fullmatch(r"[A-Za-z]", ch)) and ch.lower() not in ENGLISH_VOWELS)

def classify_short_long(
    char_duration: float,
    pos_in_letters: int,
    last_pos_in_letters: int,
    prev_vowel_duration: float | None,
) -> tuple[str, str]:
    """
    Implements the rules in bengali_phonetic_rules using durations/position,
    with a small heuristic for the vowel-context boost near the threshold.
    """
    at_edge = pos_in_letters == 0 or pos_in_letters == last_pos_in_letters
    prev_vowel_short = prev_vowel_duration is not None and prev_vowel_duration < 0.08

    if at_edge:
        # Rule 2: ignore duration at edges; default to Short.
        verdict = "Short"
        reason = "Edge position ⇒ duration rule ignored."
        return verdict, reason

    # Rule 1 + Rule 4 heuristic
    if char_duration >= 0.13 or (prev_vowel_short and char_duration >= 0.11):
        verdict = "Long"
        reason = "Middle position; duration indicates Long (geminate)."
        if prev_vowel_short and char_duration < 0.13:
            reason += " Previous vowel was very short (<0.08s), boosting likelihood."
        return verdict, reason

    verdict = "Short"
    reason = "Middle position; duration below Long threshold."
    return verdict, reason



batch_phonetic_data = []

# WhisperX loops through every word spoken in the audio
for segment in aligned_result["segments"]:
    words = segment.get("words")
    if isinstance(words, list) and words:
        for word_data in words:
            spoken_word = (word_data.get("word", "") or "").strip()
            if not spoken_word:
                continue

            w_dur = 0.0
            w_start = word_data.get("start")
            w_end = word_data.get("end")
            if w_start is not None and w_end is not None:
                w_dur = float(w_end) - float(w_start)
                print(f"\nWord: {spoken_word} (Duration: {w_dur:.3f}s)")
            else:
                print(f"\nWord: {spoken_word} (Duration: Unknown)")

            if "chars" not in word_data or not isinstance(word_data["chars"], list):
                # Attempt to extract actual character timings from the segment level
                seg_chars = segment.get("chars", [])
                actual_chars = []
                temp_idx = 0
                for c in spoken_word:
                    found = False
                    # Search forward for matching character
                    for i in range(temp_idx, len(seg_chars)):
                        sc = seg_chars[i]
                        if sc.get("char", "").lower() == c.lower():
                            if "start" in sc and "end" in sc:
                                actual_chars.append({"char": c, "start": sc["start"], "end": sc["end"]})
                                found = True
                            temp_idx = i + 1
                            break
                    if not found:
                        actual_chars.append({"char": c})
                
                # Fill in any missing ones with proportional fallback
                w_start = word_data.get("start")
                w_end = word_data.get("end")
                if w_start is not None and w_end is not None and spoken_word:
                    w_dur = float(w_end) - float(w_start)
                    avg_dur = w_dur / len(spoken_word)
                    curr_t = float(w_start)
                    for ac in actual_chars:
                        if "start" not in ac or "end" not in ac:
                            ac["start"] = curr_t
                            ac["end"] = curr_t + avg_dur
                        curr_t = float(ac["end"])
                
                word_data["chars"] = actual_chars

            # Build a letters-only index map so punctuation doesn't affect "edge" logic.
            letter_chars = [c for c in word_data["chars"] if _is_letter(c.get("char", ""))]
            if not letter_chars:
                print("[warn] No alphabetic characters in this token.")
                continue

            last_pos = len(letter_chars) - 1
            prev_vowel_dur: float | None = None
            letter_pos = -1

            
            consonant_history = []

            for char_data in word_data["chars"]:
                ch = (char_data.get("char", "") or "")
                if not _is_letter(ch):
                    continue

                letter_pos += 1
                if "start" not in char_data or "end" not in char_data:
                    continue

                dur = float(char_data["end"]) - float(char_data["start"])

                if _is_vowel(ch):
                    prev_vowel_dur = dur
                    continue

                if not _is_consonant(ch):
                    continue

                # Use fast Python heuristics for classification to save time
                verdict, reason = classify_short_long(dur, letter_pos, last_pos, prev_vowel_dur)
                
                did_analyze = True

                print(f"- Consonant '{ch}': {verdict} (dur={dur:.3f}s)")
                print(f"  Analysis: {reason}")
                consonant_history.append(f"'{ch}'")
                
                # Metrics Tracking (Prediction)
                y_pred.append(verdict)
                
            # Append to batch data for single LLM call at the end
            consonant_data_str = ", ".join(consonant_history) if consonant_history else "No consonants."
            batch_phonetic_data.append(f"Word: {spoken_word} | Consonants to classify: {consonant_data_str}")
            
    else:
        spoken_word = (segment.get("text") or "").strip()
        if not spoken_word:
            continue
        print(f"\nSegment (no word timings available): {spoken_word}")

# ---------------------------------------------------------
# ---------------------------------------------------------
# 4. FINAL LLM BATCH ANALYSIS
# ---------------------------------------------------------
if batch_phonetic_data:
    print("\n\n=== Sending batch data to LM Studio (Please wait...) ===")
    batch_text = "\n".join(batch_phonetic_data)
    try:
        resp = meaning_chain.invoke({"batch_data": batch_text})
        full_response = resp.content.strip()
        
        # Split text analysis from JSON validation
        analysis_text = full_response
        json_data = []
        
        if "```json" in full_response:
            parts = full_response.split("```json")
            analysis_text = parts[0].strip()
            json_str = parts[1].split("```")[0].strip()
            try:
                json_data = json.loads(json_str)
                # Flatten the expected labels into y_true
                for word_labels in json_data:
                    if isinstance(word_labels, list):
                        y_true.extend(word_labels)
            except Exception as je:
                print(f"\n[warn] Could not parse Validation JSON: {je}")

        print(f"\n[Final Linguistic Analysis]:\n\n{analysis_text}")
    except Exception as e:
        print(f"\n[Linguistic Analysis Failed]: {e}")

if not did_analyze:
    print("\n[warn] No analyzable speech segments/words were produced from the audio.")

# ---------------------------------------------------------
# 5. COMPREHENSIVE PERFORMANCE REPORT
# ---------------------------------------------------------
print("\n" + "="*50)
print("          FINAL PROJECT PERFORMANCE REPORT")
print("="*50)

# 1. ALIGNMENT CONFIDENCE
if alignment_scores:
    avg_conf = np.mean(alignment_scores)
    print(f"[Alignment]     Average Confidence:   {avg_conf:.2%}")

# 3. PHONETIC CLASSIFICATION METRICS (Short vs Long)
if y_true and y_pred:
    # Ensure lengths match (if LLM returned more/fewer labels, truncate to avoid crash)
    min_len = min(len(y_true), len(y_pred))
    y_true_final = y_true[:min_len]
    y_pred_final = y_pred[:min_len]

    acc = accuracy_score(y_true_final, y_pred_final)
    f1 = f1_score(y_true_final, y_pred_final, pos_label="Long", average="binary", zero_division=0)
    prec = precision_score(y_true_final, y_pred_final, pos_label="Long", average="binary", zero_division=0)
    rec = recall_score(y_true_final, y_pred_final, pos_label="Long", average="binary", zero_division=0)
    
    print("-" * 50)
    print(f"[Classification] Overall Accuracy:    {acc:.2%}")
    print(f"[Classification] Precision (Long):    {prec:.2%}")
    print(f"[Classification] Recall (Long):       {rec:.2%}")
    print(f"[Classification] F1-Score (Long):     {f1:.2%}")
    print("-" * 50)
    
    print("\nDetailed Classification Report (AI-Validated):")
    print(classification_report(y_true_final, y_pred_final, zero_division=0))
    
    print("\nConfusion Matrix (Rows: Expected, Cols: Detected):")
    labels = sorted(list(set(y_true_final + y_pred_final)))
    cm = confusion_matrix(y_true_final, y_pred_final, labels=labels)
    print(f"{'':10} " + " ".join([f"{l:10}" for l in labels]))
    for i, row in enumerate(cm):
        print(f"{labels[i]:10} " + " ".join([f"{val:10}" for val in row]))
else:
    print("\n[Classification] Metrics unavailable. LLM did not provide validation labels.")
    print(f"Debug: y_true size={len(y_true)}, y_pred size={len(y_pred)}")

print("="*50)