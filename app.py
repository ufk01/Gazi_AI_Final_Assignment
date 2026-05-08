import streamlit as st
import pickle
import numpy as np

# Sayfa yapılandırması
st.set_page_config(page_title="Spam Mesaj Tespit Sistemi", page_icon="🚫")
st.title("🚫 SMS/E-posta Spam Tespit Sistemi")
st.write("Mesajınızı aşağıya yazın, SVM modelimiz spam olup olmadığını analiz etsin.")

# Modeli ve nesneleri yükle
@st.cache_resource
def load_model():
    with open('spam_model_pack.pkl', 'rb') as f:
        return pickle.load(f)

data_pack = load_model()

# Kullanıcı girişi
user_input = st.text_area("Analiz edilecek mesajı giriniz:", placeholder="Örn: Tebrikler! 1000 TL kazandınız...")

if st.button("Analiz Et"):
    if user_input:
        # 1. TF-IDF Dönüşümü
        input_tfidf = data_pack['tfidf'].transform([user_input]).toarray()
        # 2. PCA Dönüşümü
        input_pca = data_pack['pca'].transform(input_tfidf)
        # 3. Scaling (Standardizasyon)
        input_final = data_pack['scaler'].transform(input_pca)
        
        # Tahmin
        prediction = data_pack['model'].predict(input_final)
        result = data_pack['label_encoder'].inverse_transform(prediction)[0]
        
        # Sonucu göster
        if result == 'spam':
            st.error(f"⚠️ Bu mesaj büyük ihtimalle SPAM! (Sınıf: {result.upper()})")
        else:
            st.success(f"✅ Bu mesaj güvenli görünüyor. (Sınıf: {result.upper()})")
    else:
        st.warning("Lütfen bir metin girin.")