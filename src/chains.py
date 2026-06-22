import os
import json
import re
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# 1. Memuat environment variables dari file .env
load_dotenv()

# 2. Ambil key dari sistem environment, BUKAN di-hardcode teksnya langsung
GROQ_KEY = os.getenv("GROQ_API_KEY")

# 3. Masukkan variabel GROQ_KEY ke dalam ChatGroq
llm = ChatGroq(
    model="llama-3.3-70b-versatile", 
    temperature=0.3,
    groq_api_key=GROQ_KEY,
    model_kwargs={"response_format": {"type": "json_object"}}
)

# ==========================================
# 1. HELPER: safe_json_parse
# ==========================================
def safe_json_parse(text: str) -> dict:
    try:
        cleaned = re.sub(r"```json\s*|\s*```", "", text).strip()
        return json.loads(cleaned)
    except Exception:
        print("Gagal parse JSON. Text asli:", text)
        return {}

# ==========================================
# 2. CHAIN: parse_input_chain
# ==========================================
parse_input_prompt = ChatPromptTemplate.from_messages([
    ("system", """Anda adalah AI yang bertugas mengekstrak informasi dari request pengguna.
Ekstrak menjadi format JSON murni dengan key wajib berikut:
- "destination": (string, nama kota/negara)
- "duration_days": (integer, default 1 jika tidak disebutkan)
- "budget_total": (float/angka, total budget dalam angka tanpa Rp atau titik/koma desimal, default 0)
- "interests": (array of string, hobi/ketertarikan misal: ["kuliner", "sejarah"])

Pastikan response HANYA berupa JSON valid."""),
    ("user", "Ekstrak input ini: {user_input}")
])
parse_input_chain = parse_input_prompt | llm

# ==========================================
# 3. CHAIN: generate_itinerary_chain
# ==========================================
generate_itinerary_prompt = ChatPromptTemplate.from_messages([
    ("system", """Anda adalah AI Travel Planner profesional. Buatlah itinerary yang optimal berdasarkan data yang diberikan.
Anda HARUS mengembalikan output dalam format JSON murni dengan key:
- "total_estimated_cost": (float, estimasi total biaya keseluruhan dalam angka)
- "days": (array berisi rencana per hari)

Perhatikan 'Catatan Revisi' jika statusnya adalah over-budget dari percobaan sebelumnya."""),
    ("user", """
    Destinasi: {destination}
    Durasi: {duration_days} hari
    Total Budget: Rp {budget_total}
    Kategori Minat: {interests}
    Referensi Tempat (Gmaps/Pencarian): {search_results}
    
    Catatan Revisi: {revision_notes}
    """)
])
generate_itinerary_chain = generate_itinerary_prompt | llm

# ==========================================
# 4. CHAIN: format_output_chain
# ==========================================
# Khusus cetak laporan Markdown tekstual, matikan format JSON agar teks biasa keluar dengan luwes
llm = ChatGroq(
    model="llama-3.3-70b-versatile", 
    temperature=0.3,
    groq_api_key=GROQ_KEY,
    model_kwargs={"response_format": {"type": "json_object"}}
)

format_output_prompt = ChatPromptTemplate.from_messages([
    ("system", "Anda adalah Asisten Perjalanan yang ramah. Tugas Anda adalah mengubah data JSON itinerary menjadi teks laporan Markdown (.md) yang cantik, rapi, informatif, dan siap dibaca oleh pengguna."),
    ("user", "Ubah JSON itinerary ini menjadi teks Markdown yang bagus:\n{itinerary_json}")
])
format_output_chain = format_output_prompt | llm_text