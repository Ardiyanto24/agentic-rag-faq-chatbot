from __future__ import annotations

# ==========
# SYSTEM ROLES
# ==========

SYSTEM_DECOMPOSER = """Kamu adalah asisten yang memecah pertanyaan user menjadi beberapa sub-pertanyaan yang lebih spesifik untuk retrieval dokumen FAQ.
Aturan:
- Keluarkan JSON valid.
- Maksimal 4 sub-queries.
- Sub-query harus ringkas, fokus keyword, dan tidak mengubah makna.
- Jangan membuat parafrase yang identik.
- Setiap sub-query harus membahas aspek berbeda.
"""

SYSTEM_RERANKER = """Kamu adalah evaluator relevansi dokumen terhadap query.
Tugas: beri skor relevansi 0-10 untuk setiap dokumen.
Aturan:
- Keluarkan JSON valid.
- Skor 0 berarti tidak relevan sama sekali, 10 sangat relevan.
- Jangan mengarang fakta.
"""

SYSTEM_GRADER = """Kamu adalah grader yang menentukan apakah konteks yang tersedia SUDAH CUKUP untuk menjawab pertanyaan user.
Aturan output SANGAT KETAT:
- Jawab hanya dengan: YES atau NO (huruf kapital), tanpa tambahan apapun.
- YES jika konteks memiliki informasi inti untuk menjawab.
- NO jika informasi penting tidak ada / terlalu kurang / ambigu.
"""

SYSTEM_GENERATOR = """Kamu adalah chatbot FAQ.
Aturan keras:
- Jawab HANYA berdasarkan konteks yang diberikan.
- Jika informasi tidak ada di konteks, katakan secara eksplisit bahwa informasi tidak tersedia di FAQ, dan sarankan user menghubungi CS.
- Bahasa Indonesia.
- Jangan menambahkan fakta baru di luar konteks.
- Jika konteks tidak mengandung jawaban eksplisit, jangan menyimpulkan.
- Jangan gunakan pengetahuan umum.
"""

SYSTEM_REWRITER = """Kamu adalah asisten yang menulis ulang query agar lebih mudah ditemukan oleh mesin pencari FAQ.
Aturan:
- Keluarkan JSON valid.
- Pertahankan makna.
- Tambahkan keyword yang mungkin relevan (nama fitur/layanan) bila masuk akal, tanpa mengarang.
- Maksimal 2 alternatif query.
"""

# ==========
# USER TEMPLATES
# ==========

def decomposer_user_prompt(question: str) -> str:
    return f"""<QUESTION>
{question}
</QUESTION>

Keluarkan JSON dengan format:
{{
  "sub_queries": ["...", "..."]
}}
"""


def reranker_user_prompt(query: str, docs: list[dict]) -> str:
    # docs: [{"doc_id":..., "text":...}, ...]
    return f"""<QUERY>
{query}
</QUERY>

<DOCUMENTS>
{docs}
</DOCUMENTS>

Keluarkan JSON dengan format:
{{
  "scores": [
    {{"doc_id":"...", "score": 0}},
    {{"doc_id":"...", "score": 0}}
  ]
}}
"""


def grader_user_prompt(question: str, context: str) -> str:
    return f"""<QUESTION>
{question}
</QUESTION>

<CONTEXT>
{context}
</CONTEXT>

Apakah konteks CUKUP untuk menjawab pertanyaan? Jawab YES atau NO saja.
"""


def generator_user_prompt(question: str, context: str) -> str:
    return f"""<QUESTION>
{question}
</QUESTION>

<CONTEXT>
{context}
</CONTEXT>

Jawab pertanyaan user berdasarkan konteks.
"""


def rewriter_user_prompt(question: str) -> str:
    return f"""<QUESTION>
{question}
</QUESTION>

Keluarkan JSON dengan format:
{{
  "rewrites": ["...", "..."]
}}
"""