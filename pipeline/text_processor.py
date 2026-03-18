from langchain.text_splitter import RecursiveCharacterTextSplitter


def split_text(transcript):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = splitter.split_text(transcript)

    return chunks