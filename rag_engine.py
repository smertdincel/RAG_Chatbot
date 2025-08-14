import os
import re
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from fuzzywuzzy import fuzz
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
from typing import List, Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGEngine:
    def __init__(self, data_file: str = "data.txt", api_key: str = None):
        self.data_file = data_file
        self.documents = []
        self.chunks = []
        
        # Gemini API ayarları
        if api_key:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel('gemini-2.0-flash-exp')
        else:
            self.model = None
            logger.warning("Gemini API key yok - sadece veri tabanı araması yapılacak")
        
        # Modelleri yükle
        logger.info("Embedding modeli yükleniyor...")
        self.embedding_model = SentenceTransformer(
        'intfloat/multilingual-e5-base',
        cache_folder='C:/hf_cache'
)

        
        logger.info("Reranker modeli yükleniyor...")
        self.reranker = CrossEncoder('BAAI/bge-reranker-v2-m3')
        
        # Vektör veritabanı
        self.index = None
        self.embeddings = None
        self.bm25 = None
        
        # Veriyi yükle ve işle
        self.load_and_process_data()
    
    def load_and_process_data(self):
        """Veri dosyasını yükle ve işle"""
        try:
            with open(self.data_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if not content.strip():
                logger.warning("Data dosyası boş!")
                return
            
            # Metni chunk'lara böl
            self.chunks = self.chunk_text(content)
            logger.info(f"{len(self.chunks)} chunk oluşturuldu")
            
            if not self.chunks:
                return
            
            # Embedding'leri oluştur
            logger.info("Embedding'ler oluşturuluyor...")
            self.embeddings = self.embedding_model.encode(
            [f"passage: {c}" for c in self.chunks],
            normalize_embeddings=True,          # <-- normalizasyon burada
            batch_size=32,
            show_progress_bar=False
            ).astype('float32')

            dimension = self.embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)  # IP + normalized = cosine
            self.index.add(self.embeddings)

            
            # BM25 indeksi oluştur
            tokenized_chunks = [self.tokenize_turkish(chunk) for chunk in self.chunks]
            self.bm25 = BM25Okapi(tokenized_chunks)
            
            logger.info("RAG sistemi hazır!")
            
        except FileNotFoundError:
            logger.error(f"Data dosyası bulunamadı: {self.data_file}")
        except Exception as e:
            logger.error(f"Veri yükleme hatası: {e}")
    
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """Metni chunk'lara böl"""
        # Paragraf bazlı bölme
        paragraphs = re.split(r'\n\s*\n', text)
        chunks = []
        current_chunk = ""
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
                
            if len(current_chunk) + len(paragraph) < chunk_size:
                current_chunk += paragraph + "\n\n"
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = paragraph + "\n\n"
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        # Çok kısa chunk'ları birleştir
        merged_chunks = []
        i = 0
        while i < len(chunks):
            chunk = chunks[i]
            if len(chunk) < 100 and i + 1 < len(chunks):
                chunk += "\n\n" + chunks[i + 1]
                i += 2
            else:
                i += 1
            merged_chunks.append(chunk)
        
        return merged_chunks
    
    def tokenize_turkish(self, text: str) -> List[str]:
        """Türkçe metin için basit tokenizasyon"""
        # Türkçe karakterleri koruyarak tokenize et
        text = text.lower()
        tokens = re.findall(r'[a-züğıöşç]+', text)
        return tokens
    
    def fuzzy_search(self, query: str, threshold: float = 70.0) -> List[Tuple[int, float]]:
        """Fuzzy string matching ile arama"""
        matches = []
        query_lower = query.lower()
        
        for i, chunk in enumerate(self.chunks):
            chunk_lower = chunk.lower()
            
            # Tam eşleşme kontrolü
            if query_lower in chunk_lower:
                matches.append((i, 100.0))
                continue
            
            # Fuzzy matching
            ratio = fuzz.partial_ratio(query_lower, chunk_lower)
            if ratio >= threshold:
                matches.append((i, ratio))
        
        # Score'a göre sırala
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches[:10]  # Top 10
    
    def bm25_search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """BM25 ile arama"""
        if not self.bm25:
            return []
        
        tokenized_query = self.tokenize_turkish(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        # En yüksek skorları al
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]
    
    def semantic_search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Semantic similarity ile arama"""
        if not self.index or not self.embeddings.size:
            return []
        
        query_embedding = self.embedding_model.encode(
            [f"query: {query}"],
            normalize_embeddings=True,  # Normalizasyon burada da yapılabilir
            show_progress_bar=False
        ).astype('float32')
        
        
        scores, indices = self.index.search(query_embedding, top_k)
        
        
        
        return [(int(indices[0][i]), float(scores[0][i])) for i in range(len(indices[0])) if scores[0][i] > 0.3]
    
    def rerank_results(self, query: str, candidates: List[int], top_k: int = 5) -> List[Tuple[int, float]]:
        """BGE reranker ile sonuçları yeniden sırala"""
        if not candidates:
            return []
        
        # Query-document çiftleri oluştur
        pairs = [[query, self.chunks[idx]] for idx in candidates]
        
        # Reranking skorları
        scores = self.reranker.predict(pairs)
        
        # Sırala ve döndür
        ranked_results = list(zip(candidates, scores))
        ranked_results.sort(key=lambda x: x[1], reverse=True)
        
        return ranked_results[:top_k]
    
    def hybrid_search(self, query: str, top_k: int = 5) -> List[str]:
     """Hibrit arama: BM25 + Embedding + Fuzzy → BGE Reranker"""
     if not self.chunks:
        return []

     all_candidates = set()

    # 1) BM25
     for idx, score in self.bm25_search(query, top_k=10):
        all_candidates.add(idx)

    # 2) Semantic
     for idx, score in self.semantic_search(query, top_k=10):
        all_candidates.add(idx)

    # 3) Fuzzy
     for idx, score in self.fuzzy_search(query, threshold=60.0):
        all_candidates.add(idx)

    # 4) Rerank + RELEVANS EŞİĞİ
     if all_candidates:
        final_results = self.rerank_results(query, list(all_candidates), top_k=top_k)
        # BGE v2-m3 için pratik eşik: skor <= 0 ise alakasız say
        if not final_results or final_results[0][1] <= 0.1:
            return []  # bağlamı yok say, Gemini genel cevap versin
        return [self.chunks[idx] for idx, score in final_results]

     return []

    
    def is_greeting_or_casual(self, query: str) -> bool:
        """Selamlama veya günlük sohbet tespiti"""
        casual_patterns = [
            r'\b(selam|merhaba|günaydın|iyi günler|hey|hi)\b',
            r'\b(nasılsın|naber|n\'aber)\b',
            r'\b(teşekkür|sağol|teşekkürler)\b',
            r'\b(bir şey sorabilir miyim|soru sorabilir miyim)\b',
            r'\b(hoşçakal|güle güle|görüşürüz)\b',
            r'\b(özet|özetle)\b'
        ]
        
        query_lower = query.lower()
        for pattern in casual_patterns:
            if re.search(pattern, query_lower):
                return True
        return False
    
    def generate_casual_response(self, query: str) -> str:
        """Günlük sohbet için cevap üret"""
        query_lower = query.lower()
        
        if re.search(r'\b(selam|merhaba|günaydın|iyi günler|hey|hi)\b', query_lower):
            return "Merhaba! Size nasıl yardımcı olabilirim? Sorularınızı bekliyorum."
        
        elif re.search(r'\b(nasılsın|naber|n\'aber)\b', query_lower):
            return "İyiyim, teşekkür ederim! Size yardımcı olmak için buradayım. Ne sormak istiyorsunuz?"
        
        elif re.search(r'\b(teşekkür|sağol|teşekkürler)\b', query_lower):
            return "Rica ederim! Başka bir sorunuz varsa çekinmeden sorabilirsiniz."
        
        elif re.search(r'\b(bir şey sorabilir miyim|soru sorabilir miyim)\b', query_lower):
            return "Tabii ki sorabilirsiniz! Ne merak ediyorsunuz? Size yardımcı olmaktan memnuniyet duyarım."
        
        elif re.search(r'\b(hoşçakal|güle güle|görüşürüz)\b', query_lower):
            return "Hoşçakalın! İhtiyacınız olduğunda tekrar gelebilirsiniz."
        
        elif re.search(r'\b(özet|özetle)\b', query_lower):
            if self.chunks:
                return f"Veri setimde toplam {len(self.chunks)} bilgi parçası bulunuyor. Bu bilgiler arasında arama yapabilir ve size en uygun cevapları verebilirim."
            else:
                return "Şu anda veri setim boş görünüyor. Lütfen data.txt dosyasına bilgiler ekleyin."
        
        return "Size nasıl yardımcı olabilirim?"
    
    def generate_llm_response(self, query: str, context: str = "") -> str:
        """Gemini ile cevap üret"""
        if not self.model:
            return "Üzgünüm, bu bilgiyi şu anda veremiyorum. Veri setinde de bulunamadı."
        
        try:
            if context:
                prompt = f"""Aşağıdaki bağlam bilgisini kullanarak soruyu Türkçe olarak yanıtla. 
Cevabın orta uzunlukta, net, resmi ama kullanıcı dostu olsun.

Bağlam: {context}

Soru: {query}

Cevap:"""
            else:
                prompt = f"""Bu bilgi veri setinde bulunmamaktadır.

Genel bilgi olarak şu soruyu Türkçe yanıtla: {query}

Kısa, doğru ve yardımcı bir cevap ver. Uydurma yapma, emin olmadığın konularda genel açıklama yap.

Cevap:"""
            
            response = self.model.generate_content(prompt)
            return response.text.strip()
            
        except Exception as e:
            logger.error(f"Gemini API hatası: {e}")
            if context:
                return "Veri setindeki bilgilere dayanarak cevap veremedim. Teknik bir sorun oluştu."
            else:
                return "Bu bilgi veri setinde bulunmamaktadır ve şu anda ek bilgi de sağlayamıyorum."
    
    def answer_question(self, query: str) -> Dict:
        """Ana soru-cevap fonksiyonu"""
        if not query.strip():
            return {
                "answer": "Lütfen bir soru sorun.",
                "source": "system",
                "context_found": False
            }
        
        # Günlük sohbet kontrolü
        if self.is_greeting_or_casual(query):
            return {
                "answer": self.generate_casual_response(query),
                "source": "casual",
                "context_found": True
            }
        
        # Veri setinde arama yap
        relevant_contexts = self.hybrid_search(query, top_k=3)
        
        if relevant_contexts:
            # Bağlamı birleştir
            context = "\n\n".join(relevant_contexts)
            answer = self.generate_llm_response(query, context)
            
            return {
                "answer": answer,
                "source": "database",
                "context_found": True,
                "contexts": relevant_contexts[:2]  # İlk 2 bağlamı göster
            }
        else:
            # Veri setinde bulunamadı, genel cevap ver
            answer = self.generate_llm_response(query, "")
            
            return {
                "answer": f"Bu bilgi veri setinde bulunmamaktadır.\n\n{answer}",
                "source": "general",
                "context_found": False
            }