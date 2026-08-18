"""
Local Python Server for Offline AI Processing
Runs on device/computer for privacy and offline capability

Install: pip install flask transformers torch
Run: python local_server.py
"""

from flask import Flask, request, jsonify
from transformers import pipeline
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load models (downloads on first run)
try:
    # Lightweight model for faster responses
    text_generator = pipeline("text-generation", model="distilgpt2")
    logger.info("✓ Text generation model loaded")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    text_generator = None

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': text_generator is not None
    })

@app.route('/local/generate', methods=['POST'])
def generate_response():
    """
    Generate text response
    
    Request JSON:
    {
        "inputs": "Hello, how are you?",
        "parameters": {
            "maxLength": 150,
            "temperature": 0.7
        }
    }
    """
    try:
        data = request.json
        user_input = data.get('inputs', '')
        params = data.get('parameters', {})
        
        if not user_input:
            return jsonify({'error': 'No input provided'}), 400
        
        if not text_generator:
            return jsonify({'error': 'Model not loaded'}), 503
        
        # Generate response
        logger.info(f"Generating response for: {user_input}")
        
        response = text_generator(
            user_input,
            max_length=params.get('maxLength', 150),
            temperature=params.get('temperature', 0.7),
            num_return_sequences=1,
            do_sample=True
        )
        
        generated_text = response[0]['generated_text']
        
        return jsonify({
            'generatedText': generated_text
        })
    
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/models/gpt2', methods=['POST'])
def huggingface_compatible():
    """
    Hugging Face API compatible endpoint
    Allows testing with HF API format
    """
    try:
        data = request.json
        user_input = data.get('inputs', '')
        
        if not text_generator:
            return jsonify([{'error': 'Model not loaded'}]), 503
        
        response = text_generator(
            user_input,
            max_length=150,
            do_sample=True
        )
        
        # Return in Hugging Face format
        return jsonify([{
            'generatedText': response[0]['generated_text']
        }])
    
    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify([{'error': str(e)}]), 500

@app.route('/config', methods=['GET'])
def get_config():
    """Get server configuration"""
    return jsonify({
        'host': '0.0.0.0',
        'port': 8000,
        'model': 'distilgpt2',
        'endpoints': [
            '/health',
            '/local/generate',
            '/models/gpt2',
            '/config'
        ]
    })

if __name__ == '__main__':
    logger.info("🚀 Starting Jarvis Local Server")
    logger.info("📍 Listening on http://localhost:8000")
    logger.info("💡 Use APIClient.getLocalChatService() in Android")
    
    app.run(
        host='0.0.0.0',
        port=8000,
        debug=True,
        threaded=True
    )
