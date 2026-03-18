import streamlit as st
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline.audio_extractor import extract_audio
from pipeline.transcriber import transcribe_audio
from rag.vector_store import store_chunks, retrieve_chunks
from rag.llm_generator import generate_notes
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text(transcript):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    chunks = splitter.split_text(transcript)
    return chunks


st.title("AI Video Notes Extractor & Lecture Assistant")

video_file = st.file_uploader(
    "Upload a lecture video",
    type=["mp4", "mov", "avi", "mkv"]
)

if video_file is not None:

    os.makedirs("data", exist_ok=True)
    video_path = os.path.join("data", video_file.name)

    with open(video_path, "wb") as f:
        f.write(video_file.read())

    st.video(video_path)

    if st.button("Generate Notes"):

        with st.spinner("Processing video..."):

            # 1 Extract audio
            audio_path = extract_audio(video_path)

            # 2 Transcribe
            transcript = transcribe_audio(audio_path)

            # 3 Chunk text
            chunks = split_text(transcript)

            # 4 Store in vector DB
            store_chunks(chunks)

            # 5 Generate notes
            query = "Generate structured study notes from this lecture"
            relevant_chunks = retrieve_chunks(query)

            context = " ".join(relevant_chunks)

            notes = generate_notes(context)

        st.subheader("Generated Notes")
        st.write(notes)


# -------------------------
# Ask Questions Feature
# -------------------------

st.subheader("Ask Questions About the Lecture")

query = st.text_input("Ask something about the video")

if query:

    relevant_chunks = retrieve_chunks(query)

    context = " ".join(relevant_chunks)

    answer = generate_notes(context)

    st.subheader("Answer")
    st.write(answer)