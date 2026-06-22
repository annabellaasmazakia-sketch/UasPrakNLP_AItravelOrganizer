import streamlit as st
from src.graph import create_travel_graph

st.set_page_config(page_title="AI Travel Optimizer", page_icon="✈️", layout="centered")

st.title("✈️ AI Travel Optimizer")
st.subheader("Rencanakan liburan optimal Anda dalam hitungan detik!")

# Form Input Pengguna
with st.form("travel_form"):
    destination = st.text_input("Kota Tujuan:", placeholder="Contoh: Bali, Yogyakarta, Tokyo")
    days = st.number_input("Durasi (Hari):", min_value=1, max_value=30, value=3)
    budget = st.number_input("Total Budget (Rp):", min_value=100000, value=5000000, step=500000)
    preferences = st.multiselect(
        "Kategori Wisata / Preferensi:",
        ["Alam", "Budaya", "Kuliner", "Belanja", "Ramah Anak", "Sejarah", "Petualangan"],
        default=["Alam", "Kuliner"]
    )
    submit_button = st.form_submit_button(label="Optimasi Rute & Perjalanan")

# Proses ketika tombol ditekan
if submit_button:
    if not destination:
        st.warning("Mohon masukkan kota tujuan terlebih dahulu!")
    else:
        with st.spinner("AI sedang menganalisis tempat wisata dan mengoptimalkan rute..."):
            # Jalankan LangGraph
            graph = create_travel_graph()
            
            # Sinkronisasi Initial State dengan StateGraph & nodes.py
            initial_state = {
                "user_input": f"Saya ingin pergi ke {destination} selama {days} hari dengan budget Rp {budget} dan minat {', '.join(preferences)}.",
                "destination": destination,
                "duration_days": int(days),
                "budget_total": float(budget),
                "interests": preferences,
                "search_results": [],
                "revision_count": 0,
                "revision_notes": ""
            }
            
            try:
                result = graph.invoke(initial_state)
                
                # Tampilkan Hasil Akhir dari Markdown Laporan cantik
                if result.get("final_output"):
                    st.success("✨ Itinerary Berhasil Dioptimalkan!")
                    st.markdown("---")
                    st.markdown(result["final_output"])
                else:
                    st.error("Gagal mendapatkan output yang sesuai. Silakan coba lagi.")
                    
            except Exception as e:
                st.error(f"Terjadi kesalahan pada sistem: {e}")