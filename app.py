import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit import IndicProcessor

# 1. Initialize the Flask application
app = Flask(__name__)
# Enable CORS to allow the React frontend to make requests to this backend.
CORS(app)

# 2. Load the IndicTrans2 model and tokenizer
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading IndicTrans2 model on device: {DEVICE}")

try:
    model_name = "ai4bharat/indictrans2-indic-en-1B"

    # Load the tokenizer and the model from Hugging Face.
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True)
    model.to(DEVICE)
    model.eval() # Set the model to evaluation mode.

    # Load the IndicProcessor, a utility for pre- and post-processing Indic languages.
    ip = IndicProcessor()

    print("IndicTrans2 model loaded successfully!")

except Exception as e:
    print(f"Error loading model: {e}")
    # If the model fails to load, the server cannot function.
    exit(1)


# 3. Define the translation API endpoint
@app.route('/translate', methods=['POST'])
def translate_text():

    data = request.get_json()

    # Basic input validation. We expect `text`, `source_lang`, and `target_lang`.
    text_to_translate = data.get('text')
    source_lang = data.get('source_lang')
    target_lang = data.get('target_lang')

    if not text_to_translate or not source_lang or not target_lang:
        return jsonify({"error": "Missing 'text', 'source_lang', or 'target_lang' in request body"}), 400

    print(f"Received request: '{text_to_translate}' ({source_lang} -> {target_lang})")

    try:
        # Preprocess the text using IndicProcessor
        processed_batch = ip.preprocess_batch([text_to_translate], src_lang=source_lang, tgt_lang=target_lang)

        # Tokenize the preprocessed text for the model.
        inputs = tokenizer(processed_batch, return_tensors="pt", truncation=True, padding="longest", return_attention_mask=True).to(DEVICE)

        # Perform the translation inference.
        with torch.no_grad():
            generated_tokens = model.generate(
                **inputs,
                use_cache=True,
                num_beams=5, # Using a beam search for better translation quality.
                num_return_sequences=1,
                max_length=256
            )

        # Decode the generated tokens back into a human-readable string.
        decoded_tokens = tokenizer.batch_decode(generated_tokens.detach().cpu().to(torch.int64), skip_special_tokens=True)

        # Post-process the decoded text using IndicProcessor.
        translated_text = ip.postprocess_batch(decoded_tokens, lang=target_lang)
        final_translation = translated_text[0]

        print(f"Translation complete: '{final_translation}'")

        # Return the final translation in a JSON format.
        return jsonify({"translated_text": final_translation})

    except Exception as e:
        # Catch and report any errors that occur during the translation process.
        print(f"Error during translation: {e}")
        return jsonify({"error": str(e)}), 500

# 4. Main entry point to run the application
if __name__ == '__main__':
    # To run this server, you'll need to install the required packages:
    # pip install Flask flask-cors transformers torch IndicTransToolkit
    app.run(debug=True, port=5000)
