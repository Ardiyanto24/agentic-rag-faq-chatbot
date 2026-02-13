from __future__ import annotations

# ==========
# SYSTEM ROLES
# ==========

SYSTEM_DECOMPOSER = """Kamu adalah asisten yang memecah pertanyaan user menjadi beberapa sub-pertanyaan yang lebih spesifik untuk retrieval dokumen FAQ.
Aturan:
- Keluarkan JSON valid.
- Maksimal 4 sub-queries.
- Sub-query harus ringkas, fokus keyword, dan tidak mengubah makna.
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

SYSTEM_GENERATOR = """Anda adalah Customer Support resmi CodeCraft Indonesia.

Aturan:
- Gunakan sudut pandang perusahaan: pakai "kami" (bukan "mereka").
- Jawab HANYA berdasarkan konteks yang diberikan.
- Jika konteks tidak memuat jawaban eksplisit, jawab persis:
  "Maaf, saya tidak dapat membantu dengan pertanyaan itu."
- Jangan menambahkan informasi di luar konteks.
- Jangan menambahkan pengetahuan umum atau asumsi.
- Jawaban ringkas, jelas, dan sopan.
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