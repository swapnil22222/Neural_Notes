import ffmpeg
import os

def extract_audio(video_path, output_audio="audio.wav"):
    
    if not os.path.exists(video_path):
        raise FileNotFoundError("Video file not found")

    (
        ffmpeg
        .input(video_path)
        .output(output_audio, ac=1, ar='16000')
        .run(overwrite_output=True)
    )

    return output_audio