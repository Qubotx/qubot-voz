import os
import subprocess
import wave
import pyaudio
import whisper
import torch
import time
import re
import json
import threading
import unicodedata
import numpy as np
import socket
from difflib import SequenceMatcher
from sentence_transformers import SentenceTransformer, util
from responses_dict import predefined_responses
from mqtt_control import MQTTVoiceController

# Config
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 48000
CHUNK = 1024
OUTPUT_WAVE = "input_audio.wav"
TRIGGER_WORD = "atento"
UDP_PORT = 5005

predefinidas = list(predefined_responses.keys())
torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Cargar modelos
print("🤖 Cargando modelo semántico...")
semantic_model = SentenceTransformer("hiiamsid/sentence_similarity_spanish_es")
print("🤖 Cargando Whisper...")
whisper_model = whisper.load_model("medium", device=device)

# ✅ MEJORA: Pre-calcular embeddings de respuestas predefinidas (solo una vez)
print(f"⚡ Pre-calculando embeddings de {len(predefinidas)} respuestas predefinidas...")
embeddings_predefinidas = semantic_model.encode(
    predefinidas,
    convert_to_tensor=True,
    show_progress_bar=False
)
print("✅ Embeddings pre-calculados! Sistema listo.")


def limpiar_texto(texto):
    texto = texto.lower().strip()
    texto = unicodedata.normalize("NFD", texto)
    texto = texto.encode("ascii", "ignore").decode("utf-8")
    texto = re.sub(r"[^\w\s]", "", texto)
    return texto


def record_audio_with_silence_detection(
    filename,
    silence_threshold=2000,
    silence_duration=0.5,
    max_seconds=3,
    should_stop=None,
):
    print("? Grabando...")
    audio = pyaudio.PyAudio()
    stream = audio.open(
        format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK
    )
    frames = []
    silent_chunks = 0
    silence_limit = int(silence_duration * RATE / CHUNK)
    while True:
        if should_stop and should_stop():
            print("QUEEEE????????????????")
            stream.stop_stream()
            stream.close()
            audio.terminate()
            return

        data = stream.read(CHUNK, exception_on_overflow=False)
        samples = np.frombuffer(data, dtype=np.int16)
        energy = np.max(np.abs(samples))
        if energy >= silence_threshold:
            frames.append(data)
            break
    for _ in range(int(RATE / CHUNK * max_seconds)):
        data = stream.read(CHUNK, exception_on_overflow=False)
        frames.append(data)
        samples = np.frombuffer(data, dtype=np.int16)
        energy = np.max(np.abs(samples))
        silent_chunks = silent_chunks + 1 if energy < silence_threshold else 0
        if silent_chunks > silence_limit:
            break
    stream.stop_stream()
    stream.close()
    audio.terminate()
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(audio.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b"".join(frames))
    print(f"? Audio grabado: {filename}")


def filtrar_audio(input_wav, output_wav):
    print("🔊 Filtrando...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    rnnoise_bin = os.path.join(script_dir, "rnnoise", "examples", "rnnoise_demo")
    rnnoise_lib_dir = os.path.join(script_dir, "rnnoise", ".libs")

    # Convertir a raw con sox
    subprocess.run(
        ["sox", input_wav, "-t", "raw", "-r", "48000", "-e", "signed", "-b", "16", "-c", "1", "temp_input.raw"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    # Ejecutar rnnoise con LD_LIBRARY_PATH
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = rnnoise_lib_dir
    result = subprocess.run(
        [rnnoise_bin, "temp_input.raw", "temp_output.raw"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    if result.returncode != 0:
        print(f"⚠️ rnnoise_demo failed to run. Return code: {result.returncode}")

    # Convertir de vuelta a wav con sox
    subprocess.run(
        ["sox", "-t", "raw", "-r", "48000", "-e", "signed", "-b", "16", "-c", "1", "temp_output.raw", output_wav],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    if os.path.exists("temp_input.raw"):
        os.remove("temp_input.raw")
    if os.path.exists("temp_output.raw"):
        os.remove("temp_output.raw")
    else:
        print("⚠️ temp_output.raw not found, skipping delete.")
    print(f"✅ Filtrado: {output_wav}")


def convertir_a_16khz(input_wav, output_wav):
    print("🔄 A 16kHz...")
    subprocess.run(
        ["sox", input_wav, "-r", "16000", "-c", "1", "-b", "16", output_wav],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    print(f"✅ Convertido: {output_wav}")


def transcribe_audio(filename):
    print("? Transcribiendo...")
    result = whisper_model.transcribe(filename, language="es", temperature=0.0)
    print(f"? Whisper: {result['text']}")
    return result["text"]


def find_best_audio_text_match(user_input):
    max_similarity, best_audio = 0, None
    for phrase, path in predefined_responses.items():
        sim = SequenceMatcher(None, user_input, phrase).ratio()
        if sim > max_similarity:
            max_similarity, best_audio = sim, path
    print(f"? Similitud texto: {max_similarity:.4f}")
    return best_audio, max_similarity


def find_best_audio_semantic(user_input):
    # ✅ MEJORA: Usa embeddings pre-calculados en lugar de recalcularlos cada vez
    emb_input = semantic_model.encode(user_input, convert_to_tensor=True)
    scores = util.cos_sim(emb_input, embeddings_predefinidas)
    best_idx = int(torch.argmax(scores))
    print(f"🧠 Semántico: {predefinidas[best_idx]}")
    print(f"📊 Similitud: {float(scores[0][best_idx]):.4f}")
    return predefined_responses[predefinidas[best_idx]], float(scores[0][best_idx])


sonido_entrada = (
    "play -nq -t alsa synth 0.2 sine C4-G4 sine G4 fade h 0.04 0.15 0.001 reverb 50"
)
sonido_salida = (
    "play -nq -t alsa synth 0.2 sine G4-C4 sine C4 fade h 0.04 0.15 0.001 reverb 50"
)

sonido_nodetectado = (
    "play -n synth 0.2 sine C4 sine E5 fade h 0.04 0.1 0.001 reverb 50 2>/dev/null"
)


def procesar_entrada(should_stop=None):
    record_audio_with_silence_detection(OUTPUT_WAVE, should_stop=should_stop)
    if should_stop and should_stop():
        print("2222QUEEEE????????????????")
        return

    filtrar_audio(OUTPUT_WAVE, "input_audio_filtrado.wav")
    convertir_a_16khz("input_audio_filtrado.wav", "input_audio_filtrado_16khz.wav")
    user_input = limpiar_texto(transcribe_audio("input_audio_filtrado_16khz.wav"))
    print(f"> Usuario: {user_input}")

    if user_input in predefined_responses:
        subprocess.run(
            ["aplay", predefined_responses[user_input]],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        subprocess.run(
            sonido_salida.split(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        return

    best_audio, sim = find_best_audio_text_match(user_input)
    if sim > 0.7:
        subprocess.run(
            ["aplay", best_audio],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        subprocess.run(
            sonido_salida.split(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        return

    best_audio, sem_sim = find_best_audio_semantic(user_input)
    if sem_sim > 0.5:
        subprocess.run(
            ["aplay", best_audio],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        subprocess.run(
            sonido_salida.split(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    else:
        subprocess.run(
            ["aplay", "responses/no_entender.wav"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        subprocess.run(
            sonido_nodetectado.split(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )


def flush_udp_socket(sock):
    """Read and discard all pending UDP messages from the socket buffer."""
    while True:
        try:
            sock.recvfrom(1024)
        except BlockingIOError:
            break


def listener_loop():
    mqtt_voice = MQTTVoiceController(broker="localhost", topic="qubot/voice_cmd")
    mqtt_voice.start()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", UDP_PORT))
    print("? Esperando activación por red...")

    sock.setblocking(False)
    saludar = True
    while True:
        if mqtt_voice.is_active:
            if saludar:
                subprocess.run(
                    ["aplay", predefined_responses['hola']],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                saludar = False
                flush_udp_socket(sock)
            try:
                data, _ = sock.recvfrom(1024)
                mensaje = data.decode().strip().lower()
                print(f"? Mensaje recibido: {mensaje}")
                if TRIGGER_WORD in mensaje:
                    subprocess.run(
                        sonido_entrada.split(),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
                    procesar_entrada(should_stop=lambda: not mqtt_voice.is_active)
            except BlockingIOError:
                pass
        else:
            saludar = True
            time.sleep(0.1)


if __name__ == "__main__":
    listener_loop()
