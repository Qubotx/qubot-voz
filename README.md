# Sistema de Voz Qubot

Sistema de reconocimiento y respuesta de voz para el robot Qubot usando Whisper y modelos semánticos.

## Descripción

Este sistema permite al robot Qubot:
- Escuchar y transcribir comandos de voz usando Whisper
- Procesar comandos usando coincidencia semántica
- Responder con audio pregrabado
- Activación mediante palabra clave "atento" por UDP
- Control mediante MQTT

## Requisitos

- Python 3.8+
- PyAudio
- Whisper (OpenAI)
- PyTorch con CUDA
- Sentence Transformers
- MQTT (paho-mqtt)
- Sox (para procesamiento de audio)
- RNNoise (para filtrado de ruido)

## Instalación

```bash
# Crear entorno virtual
python3 -m venv env_voz
source env_voz/bin/activate

# Instalar dependencias
pip install pyaudio whisper torch sentence-transformers paho-mqtt numpy
```

## Configuración

- **Puerto UDP**: 5005
- **MQTT Topic**: `qubot/voice_cmd`
- **Palabra clave**: "atento"
- **Rate de audio**: 48kHz
- **Modelo Whisper**: medium (con CUDA)

## Uso

```bash
# Iniciar el sistema de voz
python main.py

# O en segundo plano
nohup python main.py > /tmp/voz_qubot.log 2>&1 &
```

## Arquitectura

- `main.py`: Script principal con el loop de escucha
- `mqtt_control.py`: Controlador MQTT para activación remota
- `responses_dict.py`: Diccionario de respuestas predefinidas
- `responses/`: Directorio con archivos de audio de respuestas
- `rnnoise/`: Biblioteca para filtrado de ruido

## Optimizaciones

- **Embeddings pre-calculados**: Los embeddings de respuestas predefinidas se calculan una sola vez al iniciar
- **subprocess.run()**: Uso de subprocess en lugar de os.system() para mejor rendimiento (~45ms más rápido)
- **CUDA**: Aceleración GPU para Whisper

## Hardware

- **Plataforma**: Jetson Orin NX
- **Sistema**: Ubuntu con GNOME
- **GPU**: NVIDIA CUDA habilitado

## Autor

Proyecto Qubot - Sistema de voz
