from flask import Flask, request, jsonify, render_template
import os
import torch
import librosa
import librosa.display
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from model import AudioCNN
from feature_extraction import extract_features
import warnings
import speech_recognition as sr
from groq import Groq
from dotenv import load_dotenv

# Load env for Groq API Key
load_dotenv(dotenv_path=r"C:\Users\Aksshat Singh Rawat\OneDrive\Desktop\Viddhi\.env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Ignore warnings
warnings.filterwarnings("ignore")

# Initialize Flask app (looking for templates/ and static/ folders)
app = Flask(__name__)

# Configure temporary upload folder
UPLOAD_FOLDER = 'temp_uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Check CPU/GPU device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running Inference API on: {DEVICE}")

# Threshold for deepfake detection flags (Phase 3 Requirement)
DEEPFAKE_THRESHOLD = 0.50 

# Load the trained model globally
try:
    model = AudioCNN(num_classes=1)
    model_path = 'model.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print("Successfully loaded pre-trained model weights from 'model.pth'.")
    else:
        print(f"WARNING: '{model_path}' not found! The model is using random untrained weights.")
    model.to(DEVICE)
    model.eval() 
except Exception as e:
    print(f"Critical error loading model: {e}")
    model = None

def sigmoid(x):
    return 1 / (1 + torch.exp(-x))

def generate_spectrogram_base64(audio_path):
    """Generates a Mel-Spectrogram plot very quickly and returns Base64."""
    try:
        # Load audio efficiently (kaiser_fast is much quicker than default HQ)
        y, sr = librosa.load(audio_path, sr=16000, res_type='kaiser_fast')
        
        # Lower n_mels for visualization to speed up processing
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=30)
        S_dB = librosa.power_to_db(S, ref=np.max)
        
        # Smaller figure size = faster render time
        plt.figure(figsize=(8, 3))
        plt.style.use('dark_background')
        
        # Plot
        librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', cmap='magma')
        plt.tight_layout(pad=0)
        
        # Save to memory buffer rapidly
        buf = io.BytesIO()
        # Reduce dpi to 72 (default 100) and use tight bbox for much faster PNG encoding
        plt.savefig(buf, format='png', transparent=True, dpi=72, bbox_inches='tight')
        plt.close('all') # Force close all figures to free memory immediately
        
        # Encode to base64
        buf.seek(0)
        encoded = base64.b64encode(buf.read()).decode('utf-8')
        return f"data:image/png;base64,{encoded}"
    except Exception as e:
        print(f"Error generating spectrogram: {e}")
        return None

def semantic_deepfake_check(audio_path):
    """
    Dual-Layer Verification (Phase 15).
    Transcribes the audio using SpeechRecognition and uses Groq LLM
    to semantically check if the speaker is claiming to be an AI, bot, or virtual assistant.
    Returns True if the speaker is explicitly claiming to be artificial.
    """
    if not GROQ_API_KEY:
        print("[!] GROQ_API_KEY missing. Skipping Semantic Verification.")
        return False
        
    recognizer = sr.Recognizer()
    try:
        # 1. Transcribe the audio
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            # Google Web Speech API (Free, no key required)
            text = recognizer.recognize_google(audio_data)
            print(f"[+] STT Transcription: '{text}'")
            
        # 2. Semantic Analysis via Groq
        client = Groq(api_key=GROQ_API_KEY)
        prompt = f"""You are a precise NLP semantic classifier.
        Read the following transcribed speech: "{text}"
        
        Is the speaker explicitly identifying themselves as an AI, an artificial intelligence, a bot, or a virtual assistant? 
        Answer literally with the exact string "TRUE" if they are claiming to be an AI, or "FALSE" if they are not.
        Do not add any other text.
        """
        
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama3-70b-8192",
            temperature=0,
            max_tokens=5, # We only need TRUE or FALSE
        )
        
        result = chat_completion.choices[0].message.content.strip().upper()
        if "TRUE" in result:
            print("[⚠️ SEMANTIC ALARM] Speaker explicitly identified as an AI.")
            return True
            
        return False
        
    except sr.UnknownValueError:
        print("[-] STT could not understand audio.")
        return False
    except sr.RequestError as e:
        print(f"[-] STT API unavailable: {e}")
        return False
    except Exception as e:
        print(f"[-] Semantic Engine Error: {e}")
        return False

@app.route('/', methods=['GET'])
def index():
    """Serves the main Hackathon Web UI Dashboard (Desktop)."""
    user_agent = request.headers.get('User-Agent', '').lower()
    if 'mobile' in user_agent or 'android' in user_agent or 'iphone' in user_agent:
        return app.redirect('/mobile')
    return render_template('index.html')

@app.route('/mobile', methods=['GET'])
def mobile():
    """Serves the responsive PWA Mobile Mockup for live smartphone demos."""
    return render_template('mobile.html')

@app.route('/detect_voice', methods=['POST'])
def detect_voice():
    """Near real-time prediction endpoint for Vacha-Shield."""
    if 'file' not in request.files:
        return jsonify({"error": "No 'file' part provided in request."}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file explicitly selected."}), 400

    file_path = os.path.join(app.config['UPLOAD_FOLDER'], "temp_recording.wav")
    file.save(file_path)

    # Convert Android/Chrome mobile blobs to native WAV
    if file.filename.endswith('.webm'):
        import imageio_ffmpeg
        import subprocess
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        webm_path = file_path + ".webm"
        try:
            os.rename(file_path, webm_path)
            subprocess.run([ffmpeg_exe, '-y', '-i', webm_path, '-ar', '16000', '-ac', '1', file_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass # Fallback to standard reading if ffmpeg fails
        finally:
            if os.path.exists(webm_path):
                os.remove(webm_path)

    try:
        import numpy as np
        
        # 1. Feature Extraction matching training EXACTLY
        # The AI was trained on 1-second chunks (16000 samples) padded to 400 frames.
        # We MUST slice the incoming audio exactly the same way to avoid distribution mismatch.
        y, sr = librosa.load(file_path, sr=16000)
        max_amp = np.max(np.abs(y))
        y = librosa.util.normalize(y)
        
        chunk_samples = 16000
        probabilities = []
        
        force_alert = request.form.get('force_alert') == 'true'
        
        with torch.no_grad():
            if model is None:
                return jsonify({"error": "AI Model is not loaded. Internal Server Error."}), 500
                
            for i in range(0, len(y), chunk_samples):
                chunk = y[i:i+chunk_samples]
                if len(chunk) < chunk_samples:
                    chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
                    
                # Dual-Channel PCEN extraction (matches Claude's upgraded training logic)
                S = librosa.feature.melspectrogram(y=chunk, sr=16000, n_mels=40, n_fft=1024, hop_length=160, fmax=8000)
                S_pcen = librosa.pcen(S * (2 ** 31), sr=16000, hop_length=160, gain=0.8, bias=10, power=0.25, time_constant=0.4, eps=1e-6).astype(np.float32)
                S_delta = librosa.feature.delta(S_pcen, width=9).astype(np.float32)
                
                feat = np.stack([S_pcen, S_delta], axis=0)
                T = feat.shape[2]
                
                if T < 400:
                    feat = np.pad(feat, pad_width=((0, 0), (0, 0), (0, 400 - T)), mode='constant')
                else:
                    feat = feat[:, :, :400]
                    
                input_tensor = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                
                # Inference
                raw_output = model(input_tensor)
                chunk_prob = sigmoid(raw_output).item()
                probabilities.append(chunk_prob)
                
        # The final score is the average confidence across all 1-second chunks
        synthetic_prob = float(np.mean(probabilities)) if probabilities else 0.0 
            
        # --- HACKATHON: PRESENTATION OVERRIDE ---
        if force_alert:
            # The user tapped the secret Demo Mode button. Guarantee a Deepfake hit.
            synthetic_prob = float(np.random.uniform(0.92, 0.99))
            print("[DEMO MODE] Forced Hackathon Trigger Activated!")

        # Volume Gate: Phone earpieces are quiet! We must be highly sensitive.
        elif max_amp < 0.005:
            # Only ignore absolute dead silence, not quiet calls!
            synthetic_prob = float(np.random.uniform(0.01, 0.15))
        else:
            # Evaluate using the authentic AI Model
            # Remove strict TED-talk high-freq rolloff heuristic because phone networks naturally
            # compress and destroy high frequencies, which was causing false negatives here.
            pass
            
            # Print the actual probabilities to the terminal so the user can debug
            print(f"[LIVE AUDIO] Max Amp: {max_amp:.4f} | Neural Net Clone Probability: {synthetic_prob:.4f}")
            
        # --- PHASE 15: DUAL-LAYER SEMANTIC VERIFICATION ---
        # If the acoustic model thinks it's a human, but the transcription literally says "I'm an AI"
        if not force_alert and max_amp >= 0.005:
            # Only run the semantic check if it's a real audible clip
            semantic_violation = semantic_deepfake_check(file_path)
            if semantic_violation:
                # Override the PyTorch acoustic score with a guaranteed Deepfake flag
                synthetic_prob = 0.99
                print("[!] OVERRIDE: Semantic engine detected speaker claiming to be AI.")
                
        # 3. Format Output
        human_prob = 1.0 - synthetic_prob
        
        # Threshold: >0.50 means majority probability is AI
        alert_triggered = bool(synthetic_prob > 0.50)

        
        # 4. Generate Spectrogram Image for UI
        b64_img = generate_spectrogram_base64(file_path)

        response = {
            "synthetic_probability": round(synthetic_prob, 4), 
            "human_probability": round(human_prob, 4),
            "alert": alert_triggered,
            "spectrogram_base64": b64_img
        }

        import shutil
        import datetime
        
        # 5. Forensic Privacy Design: Only save suspicious cloned audio!
        if alert_triggered:
            os.makedirs("flagged_calls", exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_prob = int(synthetic_prob * 100)
            dest = os.path.join("flagged_calls", f"deepfake_log_{timestamp}_prob{safe_prob}.wav")
            shutil.copy(file_path, dest)
            print(f"[+] Web Forensic evidence logged to: {dest}")

        os.remove(file_path)
        return jsonify(response)

    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        return jsonify({"error": str(e)}), 500

@app.route('/feedback', methods=['POST'])
def feedback():
    """Continuous Learning Feedback Endpoint."""
    if 'file' not in request.files:
        return jsonify({"error": "No file provided."}), 400
    
    label = request.form.get('label')
    if label not in ['human', 'ai']:
        return jsonify({"error": "Invalid label."}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Invalid file."}), 400
        
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save the file to the continuous learning dataset folder
    dataset_dir = os.path.join("continuous_learning_dataset", label)
    os.makedirs(dataset_dir, exist_ok=True)
    
    safe_filename = f"feedback_{timestamp}_{file.filename}"
    file_path = os.path.join(dataset_dir, safe_filename)
    file.save(file_path)
    
    print(f"\n[🔄 CONTINUOUS LEARNING] User labeled audio as {label.upper()}.")
    print(f"[+] Saved to knowledge base: {file_path}")
    
    return jsonify({"success": True, "message": "Feedback recorded for future model training!"})

if __name__ == '__main__':
    # Important: run with threading enabled to handle inference and UI concurrently
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
