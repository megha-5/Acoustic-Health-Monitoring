
import imageio_ffmpeg
import subprocess

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

subprocess.run([
    ffmpeg,
    "-y",
    "-i", "test_audio/sample_cough.wav",
    "-ac", "1",
    "-ar", "16000",
    "-t", "5",
    "-c:a", "pcm_s16le",
    "test_audio/sample_cough_converted.wav"
], check=True)

print("Audio successfully converted to WAV!")
