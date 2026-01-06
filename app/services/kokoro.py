import io
import warnings
import numpy as np
import soundfile as sf
from kokoro import KPipeline

# Suprimir warnings de PyTorch y Kokoro
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

async def generate_audio(text: str, voice: str, lang: str):
    print("\n🚀 Iniciando síntesis de audio.\n")

    try:
        # Crear pipeline con el idioma especificado
        local_pipeline = KPipeline(lang_code=lang, repo_id='hexgrad/Kokoro-82M')
        generator = local_pipeline(text, voice=voice)

        # Recopilar todos los segmentos de audio
        audio_segments = []
        segment_count = 0

        for gs, ps, audio in generator:
            segment_count += 1
            audio_duration = len(audio) / 24000  # Duración en segundos (24kHz)
            print(f"Segmento {segment_count}: grafemas='{gs}' fonemas='{ps}' duración={audio_duration:.2f}s\n")
            audio_segments.append(audio)

        print(f"✅ Síntesis completada. {segment_count} segmentos procesados.")

        # Concatenar todos los segmentos si hay más de uno
        if audio_segments:
            combined_audio = np.concatenate(audio_segments)
            total_duration = len(combined_audio) / 24000
            print(f"\n📌 Audio concatenado: {len(combined_audio)} samples, duración total={total_duration:.2f}s\n")
        else:
            # Si no hay audio, retornar array vacío
            combined_audio = np.array([])
            print("\n⚠️ Advertencia: No se generó audio.\n")

        # Crear archivo WAV en memoria
        buffer = io.BytesIO()
        sf.write(buffer, combined_audio, 24000, format='WAV')
        buffer.seek(0)

        audio_size = len(buffer.getvalue())
        print(f"📌 Archivo WAV creado: {audio_size} bytes\n")

        return buffer.getvalue()
    except Exception as e:
        print(f"❌ Error en síntesis de audio: {e}")
        raise
