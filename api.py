from fastapi import FastAPI, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import ollama
import uvicorn
import fitz 
import os
import json
import numpy as np

app = FastAPI()
VEKTOR_VERITABANI = ".vektor_db.json"
sohbet_gecmisi = []

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

def metni_parcalara_bol(metin, kelime_sayisi=150):
    kelimeler = metin.split()
    return [' '.join(kelimeler[i:i + kelime_sayisi]) for i in range(0, len(kelimeler), kelime_sayisi)]

def vektore_cevir(metin):
    yanit = ollama.embeddings(model='nomic-embed-text', prompt=metin)
    return yanit['embedding']

def kosinus_benzerligi_hesapla(vec1, vec2):
    v1, v2 = np.array(vec1), np.array(vec2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

@app.get("/", response_class=HTMLResponse)
async def ana_sayfa():
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    return "index.html dosyası bulunamadı!"

@app.post("/ogren")
async def ogren(dosya: UploadFile = File(...)):
    global sohbet_gecmisi
    try:
        pdf_data = await dosya.read()
        doc = fitz.open(stream=pdf_data, filetype="pdf")
        metin = " ".join([" ".join(sayfa.get_text().split()) for sayfa in doc])
        doc.close()

        if len(metin) < 10:
            return {"durum": "hata", "mesaj": "PDF içeriği boş veya okunamadı."}

        parcalar = metni_parcalara_bol(metin, 150)
        veritabani = []
        for parca in parcalar:
            vektor = vektore_cevir(parca)
            veritabani.append({"metin": parca, "vektor": vektor})

        with open(VEKTOR_VERITABANI, "w", encoding="utf-8") as f:
            json.dump(veritabani, f)
        
        sohbet_gecmisi.clear()
        return {"durum": "başarılı"}
    except Exception as e:
        return {"durum": "hata", "mesaj": str(e)}

@app.post("/sor")
async def sor(request: Request):
    global sohbet_gecmisi
    
    if not os.path.exists(VEKTOR_VERITABANI):
        return {"standart_cevap": "Önce bir PDF yüklemelisiniz!", "muhammed_cevap": "PDF bulunamadı."}

    with open(VEKTOR_VERITABANI, "r", encoding="utf-8") as f:
        veritabani = json.load(f)

    data = await request.json()
    soru = data.get("soru_metni")

    soru_vektoru = vektore_cevir(soru)

    skorlar = []
    for eleman in veritabani:
        skor = kosinus_benzerligi_hesapla(soru_vektoru, eleman["vektor"])
        skorlar.append((skor, eleman["metin"]))
    
    skorlar.sort(key=lambda x: x[0], reverse=True)
    filtrelenmis_baglam = "\n\n".join([metin for skor, metin in skorlar[:3]])

    gecmis_metin = ""
    if len(sohbet_gecmisi) > 0:
        gecmis_metin = "--- Önceki Konuşmalarımız ---\n"
        for tur in sohbet_gecmisi:
            gecmis_metin += f"Kullanıcı: {tur['soru']}\nAsistan: {tur['cevap']}\n"
        gecmis_metin += "-----------------------------\n\n"

    # --- ALTIN ORAN PROMPTU: HEM UYDURMA YASAĞI HEM TEST FORMATI ---
    user_prompt = f"""### TALİMAT:
Sen akademik bir asistansın. SADECE aşağıdaki 'BAĞLAM' metnindeki bilgileri kullanarak 'İSTEK' kısmını yanıtla.

HAYATİ KURALLAR:
1. UYDURMA YASAĞI: Eğer kullanıcının sorusu veya isteği BAĞLAM metninde GEÇMİYORSA (örneğin Fenerbahçe, futbol vb. alakasız konularsa) KESİNLİKLE uydurma! Sadece "Bu belgede bilgi bulunmamaktadır." yaz ve dur.
2. SINAV FORMATI: Eğer kullanıcı "test, sınav veya soru hazırla" derse ve bilgi metinde varsa, MUTLAKA 3 adet çoktan seçmeli soru hazırla. Her sorunun altına A), B), C), D) şıklarını ve Doğru Cevabı ekle.
3. SADECE Türkçe dilini kullan.

### BAĞLAM:
{filtrelenmis_baglam}

{gecmis_metin}### İSTEK:
{soru}

### YANIT:"""

    yanitlar = {}
    
    for model_id, key in [('llama3.2', 'standart_cevap'), ('muhammedv4', 'muhammed_cevap')]:
        try:
            res = ollama.chat(
                model=model_id, 
                messages=[{'role': 'user', 'content': user_prompt}],
                options={"temperature": 0.2} # Hem uydurmayı keser, hem formatı korur
            )
            cevap = res['message']['content']
            yanitlar[key] = cevap if cevap.strip() else "Model boş yanıt döndürdü, lütfen tekrar deneyin."
        except Exception as e:
            yanitlar[key] = f"Hata: {str(e)}"

    sohbet_gecmisi.append({"soru": soru, "cevap": yanitlar['muhammed_cevap']})
    if len(sohbet_gecmisi) > 4:
        sohbet_gecmisi.pop(0)

    return {**yanitlar, "sayfalar": [1], "gecmis": sohbet_gecmisi}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)