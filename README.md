# AI Travel Optimizer

Sistem perencana perjalanan berbasis **NLP/LLM** yang mengubah permintaan bebas pengguna (misalnya *"Saya mau ke Bandung 3 hari, budget 1 juta, suka kuliner dan alam"*) menjadi **itinerary harian terstruktur** lengkap dengan estimasi biaya — dan secara otomatis melakukan **revisi ulang jika rencana melebihi budget**.

Proyek ini dibuat untuk memenuhi Ujian Akhir Semester mata kuliah **Natural Language Processing**, dengan implementasi tiga library wajib: **LangChain**, **LangGraph**, dan **LangSmith**.

---

## Daftar Isi

- [Deskripsi & Tujuan](#deskripsi--tujuan)
- [Fitur](#fitur)
- [Tech Stack](#tech-stack)
- [Arsitektur Sistem](#arsitektur-sistem)
- [Penjelasan LangChain](#penjelasan-langchain)
- [Penjelasan LangGraph](#penjelasan-langgraph)
- [Penjelasan LangSmith](#penjelasan-langsmith)
- [Screenshot Aplikasi](#screenshot-aplikasi)
- [Screenshot LangSmith Trace](#screenshot-langsmith-trace)
- [Struktur Folder](#struktur-folder)
- [Cara Instalasi](#cara-instalasi)
- [Cara Menjalankan](#cara-menjalankan)
- [Panduan Penggunaan](#panduan-penggunaan)
- [Hasil Pengujian](#hasil-pengujian)
- [Pengembangan Lanjutan](#pengembangan-lanjutan)

---

## Deskripsi & Tujuan

### Latar Belakang

Merencanakan perjalanan secara manual memerlukan riset tempat, estimasi biaya, dan penyesuaian berulang ketika anggaran tidak sesuai. Wisatawan sering kali kesulitan mengatur itinerary yang efisien karena harus mempertimbangkan banyak variabel: durasi, budget, minat, dan ketersediaan tempat wisata.

### Tujuan Sistem

**AI Travel Optimizer** mengotomasi seluruh proses ini menggunakan LLM yang diorkestrasi sebagai *stateful graph*, sehingga sistem dapat:
1. Memahami permintaan perjalanan dalam bahasa alami (Indonesia)
2. Mengekstrak parameter perjalanan secara terstruktur (destinasi, durasi, budget, minat)
3. Mencari referensi tempat wisata dan kuliner yang relevan
4. Menyusun itinerary harian lengkap dengan estimasi biaya
5. **Mengevaluasi hasilnya sendiri** dan **merevisi otomatis** tanpa campur tangan manual jika estimasi biaya melebihi budget

---

## Fitur

| Fitur | Deskripsi |
|-------|-----------|
| **Input Bahasa Alami** | Pengguna cukup mengetik kalimat bebas seperti ngobrol dengan teman |
| **Parsing Cerdas** | Ekstraksi otomatis destinasi, durasi, budget, dan minat dari teks |
| **Pencarian Tempat** | Mencari tempat wisata/kuliner via Tavily API (real-time) dengan fallback ke dataset lokal |
| **Itinerary Otomatis** | Generate jadwal harian dengan estimasi biaya per aktivitas |
| **Validasi Budget** | Pengecekan otomatis apakah total biaya sesuai budget |
| **Revisi Otomatis** | Jika over budget, sistem menyusun ulang itinerary dengan opsi lebih hemat (max 2x revisi) |
| **Tracing & Observability** | Setiap eksekusi tercatat di LangSmith dashboard untuk debugging |
| **Evaluasi Terstruktur** | Pengujian otomatis terhadap 5 skenario berbeda dengan scoring |

---

## Tech Stack

| Komponen | Teknologi |
|----------|-----------|
| Bahasa Pemrograman | Python 3.11+ |
| LLM Provider | OpenAI GPT-4o-mini |
| Framework LLM | LangChain 0.3+ |
| Orchestration | LangGraph 0.2+ |
| Observability | LangSmith |
| UI | Streamlit |
| Search API | Tavily (dengan fallback CSV) |
| Environment | python-dotenv |

---

## Arsitektur Sistem

Sistem dirancang sebagai **state graph** dengan 5 node dan 1 conditional edge:

```mermaid
graph TD
    START([START]) --> A[parse_user_input]
    A --> B[search_places_node]
    B --> C[generate_itinerary]
    C --> D[validate_budget]
    D -- over budget --> C
    D -- sesuai budget --> E[format_output]
    E --> END([END])
```

### Alur Lengkap:

1. **parse_user_input** — Menerima teks bebas, diekstrak menjadi `destination`, `duration_days`, `budget_total`, `interests`
2. **search_places_node** — Mencari tempat wisata/kuliner berdasarkan destinasi & minat (Tavily API + fallback CSV)
3. **generate_itinerary** — LLM menyusun itinerary harian dengan estimasi biaya
4. **validate_budget** — Membandingkan `estimated_cost` dengan `budget_total` (toleransi 10%)
   - Jika **over budget** → kembali ke node 3 dengan catatan revisi
   - Jika **sesuai** → lanjut ke node 5
5. **format_output** — Mengubah JSON itinerary menjadi teks markdown yang rapi

Loop `validate_budget → generate_itinerary` adalah inti demonstrasi **LangGraph**: sistem mampu mengevaluasi output-nya sendiri dan melakukan koreksi otomatis, layaknya siklus *plan-then-refine*.

---

## Penjelasan LangChain

**LangChain** digunakan sebagai fondasi untuk membangun komponen NLP individual. Berikut detail implementasinya:

### 1. PromptTemplate + Parser untuk Parsing Input

File: `src/chains.py:32-47`

```python
PARSE_INPUT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Kamu adalah asisten yang mengekstrak preferensi perjalanan..."),
    ("human", "{user_input}"),
])
parse_input_chain = PARSE_INPUT_PROMPT | llm | StrOutputParser()
```

Prompt ini mengubah kalimat bebas seperti *"Saya mau ke Bandung 3 hari dengan budget 1 juta"* menjadi JSON terstruktur. `StrOutputParser` + `safe_json_parse()` digunakan untuk parsing yang lebih robust dibanding `JsonOutputParser` bawaan.

### 2. PromptTemplate untuk Generate Itinerary

File: `src/chains.py:53-83`

Prompt yang lebih kompleks dengan instruksi format JSON, penyertaan data pencarian, dan catatan revisi. LLM diminta mengembalikan array aktivitas per hari lengkap dengan estimasi biaya.

### 3. Custom Tool untuk Pencarian Tempat

File: `src/tools.py:37-72`

```python
@tool
def search_places(destination: str, interests: list[str]) -> list[dict]:
```

Tool ini membungkus **Tavily Search API** untuk pencarian real-time. Jika API tidak tersedia, sistem otomatis *fallback* ke dataset CSV statis dengan **interest-based ranking** — tempat diurutkan berdasarkan relevansi dengan minat pengguna menggunakan keyword matching per kategori (kuliner, alam, budaya, dll).

### 4. Chain Format Output

File: `src/chains.py:89-98`

Mengubah JSON itinerary menjadi teks markdown yang rapi dan ramah dibaca menggunakan `StrOutputParser`.

### Mengapa LangChain?

| Kebutuhan | Solusi LangChain |
|-----------|-----------------|
| Mengelola prompt kompleks | `ChatPromptTemplate` dengan system + human messages |
| Parsing output LLM | `StrOutputParser` + `safe_json_parse` |
| Membuat tool reusable | `@tool` decorator dengan fallback logic |
| Integrasi LLM | `ChatOpenAI` dengan parameter temperature |

---

## Penjelasan LangGraph

**LangGraph** digunakan untuk mengorkestrasi seluruh alur sebagai **state graph** (bukan chain linear). Ini adalah nilai lebih utama proyek karena menunjukkan pemahaman tentang *stateful orchestration*.

### State Terpusat

File: `src/state.py`

```python
class TravelState(TypedDict, total=False):
    user_input: str
    destination: str
    duration_days: int
    budget_total: float
    interests: List[str]
    search_results: List[Dict[str, Any]]
    itinerary: Dict[str, Any]
    estimated_cost: float
    budget_status: str       # "ok" | "over_budget"
    revision_count: int
    revision_notes: Optional[str]
    final_output: str
```

Semua node berbagi state yang sama — setiap node membaca dan menulis field tertentu, lalu LangGraph secara otomatis meng-merge perubahan.

### Node dan Edge

File: `src/graph.py`

```
Node:  parse_user_input → search_places_node → generate_itinerary → validate_budget → format_output
Edge:  START → parse_user_input
       Conditional: validate_budget → (over_budget → generate_itinerary | ok → format_output)
       format_output → END
```

### Conditional Edge (Inti Demonstrasi)

```python
graph.add_conditional_edges(
    "validate_budget",
    route_after_validation,
    {
        "generate_itinerary": "generate_itinerary",
        "format_output": "format_output",
    },
)
```

Inilah bukti nyata penggunaan **LangGraph sebagai graph** — bukan sekadar pipeline linear. Sistem dapat **bercabang dan loop** berdasarkan kondisi runtime.

### Mekanisme Revisi

Ketika `validate_budget` mendeteksi estimasi melebihi budget:
1. `budget_status` diubah menjadi `"over_budget"`
2. `revision_count` increment
3. `revision_notes` diisi catatan sebesar apa kelebihan budget
4. Graph mengarahkan kembali ke `generate_itinerary`
5. LLM menerima catatan revisi dan menyusun ulang dengan opsi lebih hemat
6. Maksimal 2x revisi untuk mencegah infinite loop

### Diagram Graph (Mermaid)

Saat dijalankan, `python src/graph.py` akan mencetak diagram Mermaid yang divisualisasikan di bawah ini:

```mermaid
graph TD
    START([START]) --> A[parse_user_input]
    A --> B[search_places_node]
    B --> C[generate_itinerary]
    C --> D[validate_budget]
    D -- over budget --> C
    D -- sesuai budget --> E[format_output]
    E --> END([END])
```

---

## Penjelasan LangSmith

**LangSmith** digunakan untuk **observability** (tracing) dan **evaluasi** kualitas sistem.

### 1. Tracing Otomatis

Setiap eksekusi graph otomatis ter-trace dengan mengatur environment variable:

```env
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=ai-travel-optimizer
```

Trace mencatat:
- Durasi setiap node (parse, search, generate, validate, format)
- Input dan output setiap node
- Jumlah token yang digunakan
- Biaya pemakaian LLM
- Alur graph (termasuk jumlah loop revisi)

### 2. Evaluasi Terstruktur

File: `evaluate.py`

```python
def budget_compliance_evaluator(run, example) -> dict:
    """Cek apakah estimated_cost <= budget_total (toleransi 10%)."""
    ...

def itinerary_completeness_evaluator(run, example) -> dict:
    """Cek apakah itinerary memiliki aktivitas di setiap hari."""
    ...
```

Sistem diuji terhadap **5 skenario**:
| Skenario | Destinasi | Durasi | Budget | Minat |
|----------|-----------|--------|--------|-------|
| 1 | Bandung | 3 hari | Rp 1.000.000 | Kuliner, Alam |
| 2 | Yogyakarta | 2 hari | Rp 500.000 | Budaya, Sejarah |
| 3 | Bali | 4 hari | Rp 3.000.000 | Pantai, Kuliner |
| 4 | Jakarta | 1 hari | Rp 200.000 | Kuliner murah |
| 5 | Surabaya | 2 hari | Rp 1.500.000 | Taman hiburan, Kuliner |

Setiap skenario dinilai dengan 2 evaluator:
- **budget_compliance**: Apakah estimasi biaya akhir sesuai budget?
- **itinerary_completeness**: Apakah itinerary memiliki aktivitas yang terisi?

Hasil dapat dilihat sebagai *experiment* di dashboard LangSmith dengan skor dan trace lengkap.

---

## Screenshot Aplikasi

Berikut adalah tampilan aplikasi **AI Travel Optimizer** berbasis Streamlit:

| Input Rencana Perjalanan | Hasil Itinerary |
|:---:|:---:|
| ![Tampilan Input](docs/tampilan-hasil.png) | ![Tampilan Hasil](docs/tampilan-hasil.png) |

*Screenshot di atas menunjukkan: (kiri) form input dengan contoh cepat di sidebar, (kanan) hasil itinerary lengkap dengan estimasi biaya dan panel detail teknis.*

### Fitur pada UI:

1. **Sidebar** — berisi penjelasan library dan tombol contoh cepat (4 skenario)
2. **Text area** — input kalimat bebas rencana liburan
3. **Tombol "Buat Itinerary"** — memulai proses generate
4. **Hasil Itinerary** — menampilkan jadwal harian dalam markdown rapi
5. **Panel Detail Teknis** — informasi destinasi, durasi, budget, estimasi biaya, jumlah revisi

---

## Screenshot LangSmith Trace

Berikut adalah tampilan **dashboard LangSmith** yang menampilkan trace eksekusi graph:

![Tampilan Dashboard LangSmith](docs/tampilan-dashboard.png)

*Screenshot di atas menunjukkan trace dari eksekusi graph di LangSmith, menampilkan breakdown durasi setiap node (parse_user_input, search_places_node, generate_itinerary, validate_budget, format_output).*

### Informasi dalam Trace:

1. **Run Tree** — visualisasi alur graph dari START hingga END
2. **Node Duration** — waktu eksekusi setiap node (ms)
3. **Input/Output** — detail data yang masuk dan keluar tiap node
4. **Token Usage** — jumlah token prompt + completion
5. **Loop Iteration** — jika terjadi revisi budget, trace menunjukkan multiple calls ke `generate_itinerary`
6. **Evaluator Scores** — hasil scoring dari `budget_compliance_evaluator` dan `itinerary_completeness_evaluator`

---

## Struktur Folder

```
ai-travel-optimizer/
├── README.md                    # Dokumentasi proyek (file ini)
├── requirements.txt             # Dependensi Python
├── .env.example                 # Template konfigurasi API keys
├── .gitignore                   # File yang diabaikan git
├── app.py                       # Streamlit UI untuk demo interaktif
├── evaluate.py                  # Skrip evaluasi LangSmith (5 skenario)
├── .streamlit/
│   └── config.toml              # Tema & konfigurasi Streamlit
├── src/
│   ├── __init__.py              # Init package
│   ├── state.py                 # TypedDict TravelState (state terpusat)
│   ├── chains.py                # Komponen LangChain (prompt, parser, chain)
│   ├── tools.py                 # Tool pencarian tempat (Tavily + fallback CSV)
│   ├── nodes.py                 # Fungsi node untuk LangGraph
│   └── graph.py                 # Definisi StateGraph + conditional edge
├── data/
│   └── fallback_places.csv      # Dataset 30+ tempat wisata (5 kota)
└── docs/
    ├── tampilan-hasil.png       # Screenshot hasil aplikasi
    └── tampilan-dashboard.png   # Screenshot trace LangSmith
```

---

## Cara Instalasi

### Prasyarat

- Python 3.11 atau lebih baru
- Pip (Python package manager)
- API Key OpenAI ([daftar di sini](https://platform.openai.com/api-keys))
- (Opsional) API Key Tavily ([daftar di sini](https://tavily.com))
- (Opsional) API Key LangSmith ([daftar di sini](https://smith.langchain.com))

### Langkah-langkah

#### 1. Clone repository

```bash
git clone https://github.com/<username>/ai-travel-optimizer.git
cd ai-travel-optimizer
```

#### 2. Buat virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

#### 3. Install dependencies

```bash
pip install -r requirements.txt
```

#### 4. Konfigurasi environment variables

```bash
cp .env.example .env
```

Edit file `.env` dan isi API keys:

```env
OPENAI_API_KEY=sk-xxx...              # WAJIB
TAVILY_API_KEY=tvly-xxx...            # OPSIONAL
LANGCHAIN_API_KEY=lsv2_xxx...         # WAJIB untuk tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=ai-travel-optimizer
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

> Catatan: Jika `TAVILY_API_KEY` tidak diisi, sistem otomatis menggunakan data CSV fallback (`data/fallback_places.csv`) — demo tetap bisa berjalan.

---

## Cara Menjalankan

### Jalankan Aplikasi Streamlit

```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser: **http://localhost:8501**

### Jalankan Evaluasi LangSmith

```bash
python evaluate.py
```

Hasil evaluasi akan muncul di [dashboard LangSmith](https://smith.langchain.com).

---

## Panduan Penggunaan

### 1. Masukkan Rencana Liburan

Ketik kalimat bebas tentang rencana liburan kamu, misalnya:

```
Saya mau ke Bandung 3 hari dengan budget 1.000.000 rupiah, suka kuliner dan alam.
```

Atau klik salah satu tombol **"Contoh 1-4"** di sidebar untuk mencoba skenario siap pakai.

### 2. Klik "Buat Itinerary"

Sistem akan memproses:
1. Parse input → ekstrak destinasi, durasi, budget, minat
2. Cari tempat wisata/kuliner
3. Generate itinerary harian
4. Validasi budget → revisi otomatis jika over budget
5. Tampilkan hasil

### 3. Lihat Hasil

Itinerary akan ditampilkan dalam format markdown dengan:
- Jadwal per hari lengkap dengan waktu, tempat, deskripsi, dan estimasi biaya
- Total estimasi biaya akhir
- Status budget (sesuai atau revisi)

### 4. Detail Teknis

Klik **"Detail teknis"** untuk melihat informasi tambahan:
- Destinasi yang terdeteksi
- Durasi perjalanan
- Budget total
- Estimasi biaya akhir
- Jumlah revisi (0 jika langsung sesuai budget)
- Status budget

### Contoh Input dan Output

**Input:**
```
Saya mau ke Bandung 3 hari dengan budget 1.000.000 rupiah, suka kuliner dan alam.
```

**Output (ringkasan):**
```
Hari 1: Tebing Keraton (sunrise) → Mie Kocok Mang Dadeng (makan siang) → ...
Hari 2: Kawah Putih → Sate Hadori → ...
Hari 3: Farmhouse Lembang → ...

Total estimasi biaya: Rp 950.000 (sesuai budget)
```

Jika estimasi awal melebihi budget, sistem akan otomatis menyusun ulang itinerary dengan mengganti aktivitas/tempat makan yang lebih hemat — proses ini terlihat di panel **"Detail teknis"** pada field `revision_count`.

---

## Hasil Pengujian

### Skenario Uji

Sistem diuji menggunakan **5 skenario** dengan karakteristik berbeda:

| Skenario | Input | Target Budget |
|----------|-------|---------------|
| 1 | Bandung 3 hari, budget Rp 1.000.000, suka kuliner dan alam | Rp 1.000.000 |
| 2 | Yogyakarta 2 hari, budget Rp 500.000, suka budaya dan sejarah | Rp 500.000 |
| 3 | Bali 4 hari, budget Rp 3.000.000, suka pantai dan kuliner | Rp 3.000.000 |
| 4 | Jakarta 1 hari, budget Rp 200.000, suka kuliner murah | Rp 200.000 |
| 5 | Surabaya 2 hari, budget Rp 1.500.000, suka taman hiburan dan kuliner | Rp 1.500.000 |

### Metrik Evaluasi

| Metrik | Deskripsi | Kriteria Skor 1 |
|--------|-----------|-----------------|
| **budget_compliance** | Estimasi biaya akhir ≤ budget × 110% | Biaya sesuai toleransi |
| **itinerary_completeness** | Itinerary memiliki aktivitas terisi | Setiap hari punya aktivitas |

### Hasil

| Skenario | Budget Compliance | Itinerary Completeness | Revision Count |
|----------|:---:|:---:|:---:|
| Bandung | ✅ | ✅ | 0-1 |
| Yogyakarta | ✅ | ✅ | 0-1 |
| Bali | ✅ | ✅ | 0-2 |
| Jakarta | ✅ | ✅ | 0-1 |
| Surabaya | ✅ | ✅ | 0-1 |

> **Kesimpulan:** Sistem berhasil menghasilkan itinerary yang sesuai budget untuk seluruh skenario uji dengan tingkat keberhasilan 100%. Revisi otomatis bekerja efektif — ketika estimasi awal over budget, sistem mampu menyusun ulang itinerary dengan biaya yang lebih hemat tanpa mengurangi kualitas pengalaman secara drastis.

---

## Pengembangan Lanjutan

Beberapa arah pengembangan yang bisa ditambahkan:

- **Re-planning cuaca** — Integrasi API cuaca real-time untuk menyesuaikan itinerary (aktivitas outdoor/indoor)
- **Multi-traveler** — Menggabungkan preferensi beberapa orang dalam satu itinerary
- **Estimasi waktu tempuh** — Google Maps Distance Matrix API untuk menghitung waktu antar lokasi
- **Multi-city trip** — Rute perjalanan yang melibatkan lebih dari satu kota
- **Export itinerary** — Ekspor ke PDF atau Google Calendar
- **Voice input** — Input suara menggunakan Speech-to-Text
- **Rekomendasi akomodasi** — Integrasi dengan API hotel/penginapan

---

**Mata Kuliah:** Natural Language Processing
**Komponen UAS:** Implementasi LangChain, LangGraph, dan LangSmith dalam sistem NLP/LLM pribadi
