import tempfile
from pathlib import Path
import streamlit as st
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from src.audio_pipeline import extract_features
st.set_page_config(page_title="Cough Audio Research")
st.title("Cough Audio Research")
st.warning("Research demonstration only. No validated pneumonia classifier is available.")
audio=st.file_uploader("Upload cough recording",type=["wav"])
if audio:
    st.audio(audio.getvalue(),format="audio/wav")
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"sample.wav"
        p.write_bytes(audio.getvalue())
        try:
            y,sr=librosa.load(p,sr=16000,duration=5)
            features=extract_features(p)
            fig,ax=plt.subplots()
            librosa.display.waveshow(y,sr=sr,ax=ax)
            ax.set_title("Input waveform")
            st.pyplot(fig)
            plt.close(fig)
            fig,ax=plt.subplots()
            mel=librosa.power_to_db(librosa.feature.melspectrogram(y=y,sr=sr),ref=np.max)
            im=librosa.display.specshow(mel,sr=sr,x_axis="time",y_axis="mel",ax=ax)
            fig.colorbar(im,ax=ax,format="%+2.0f dB")
            ax.set_title("Mel spectrogram")
            st.pyplot(fig)
            plt.close(fig)
            st.metric("Extracted features",len(features))
            st.json({"classification":"not available","features":features.tolist()})
        except Exception as exc:
            st.error(str(exc))
