from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import logging
from rag_engine import RAGEngine
from dotenv import load_dotenv

# Environment variables yükle
load_dotenv()

app = Flask(__name__)
CORS(app)

# Logging ayarları
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# RAG Engine'i başlat
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
rag_engine = RAGEngine(data_file="data.txt", api_key=GEMINI_API_KEY)

@app.route('/')
def index():
    """Ana sayfa"""
    return render_template('index.html')

@app.route('/health')
def health():
    """Sistem durumu kontrolü"""
    status = {
        "status": "healthy",
        "data_loaded": len(rag_engine.chunks) > 0,
        "total_chunks": len(rag_engine.chunks),
        "gemini_available": rag_engine.model is not None
    }
    return jsonify(status)

@app.route('/chat', methods=['POST'])
def chat():
    """Chat endpoint"""
    try:
        data = request.get_json()
        
        if not data or 'message' not in data:
            return jsonify({
                "error": "Mesaj bulunamadı",
                "answer": "Lütfen bir mesaj gönderin."
            }), 400
        
        query = data['message'].strip()
        
        if not query:
            return jsonify({
                "error": "Boş mesaj",
                "answer": "Lütfen bir soru sorun."
            }), 400
        
        # RAG sisteminden cevap al
        result = rag_engine.answer_question(query)
        
        # Response formatı
        response = {
            "answer": result["answer"],
            "source": result["source"],
            "context_found": result.get("context_found", False),
            "timestamp": None
        }
        
        # Bağlam bilgilerini ekle (opsiyonel)
        if "contexts" in result:
            response["contexts"] = result["contexts"]
        
        logger.info(f"Query: {query[:50]}... | Source: {result['source']}")
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        return jsonify({
            "error": "Sistem hatası",
            "answer": "Üzgünüm, bir hata oluştu. Lütfen tekrar deneyin."
        }), 500

@app.route('/reload_data', methods=['POST'])
def reload_data():
    """Veri dosyasını yeniden yükle"""
    try:
        global rag_engine
        rag_engine.load_and_process_data()
        
        return jsonify({
            "message": "Veri başarıyla yeniden yüklendi",
            "total_chunks": len(rag_engine.chunks)
        })
        
    except Exception as e:
        logger.error(f"Data reload error: {e}")
        return jsonify({
            "error": "Veri yükleme hatası",
            "message": str(e)
        }), 500

@app.route('/stats')
def stats():
    """Sistem istatistikleri"""
    return jsonify({
        "total_chunks": len(rag_engine.chunks),
        "data_file_exists": os.path.exists("data.txt"),
        "gemini_configured": rag_engine.model is not None,
        "models_loaded": {
            "embedding": rag_engine.embedding_model is not None,
            "reranker": rag_engine.reranker is not None,
            "bm25": rag_engine.bm25 is not None,
            "faiss": rag_engine.index is not None
        }
    })

if __name__ == '__main__':
    print("🚀 RAG AI Chat Sistemi Başlatılıyor...")
    print(f"📊 Yüklenen chunk sayısı: {len(rag_engine.chunks)}")
    print(f"🤖 Gemini API: {'✅ Aktif' if rag_engine.model else '❌ Pasif'}")
    print("🌐 Server: http://localhost:5000")
    print("=" * 50)
    
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)