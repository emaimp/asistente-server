import os
import whisper
import tempfile

# Cargar el modelo una vez (tiny, base, small, medium, large)
model = whisper.load_model("medium")

async def transcribe_audio(file):
    print(f"\n🚀 Iniciando reconocimiento de audio.\n")
    
    # Guardar archivo temporalmente
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        audio_data = await file.read()
        tmp.write(audio_data)
        tmp.close()  # Cerrar el archivo para que FFmpeg pueda leerlo
        
        print(f"📌 Archivo temporal creado: {tmp.name} ({len(audio_data)} bytes)\n")
        
        result = model.transcribe(tmp.name, verbose=True)  # verbose=True para más detalles
        
        # Mostrar detalles de los segmentos
        if 'segments' in result:
            print(f"\n✅ Transcripción completada. {len(result['segments'])} segmentos encontrados:\n")
            for i, segment in enumerate(result['segments'], 1):
                start_time = f"{int(segment['start'] // 60):02d}:{segment['start'] % 60:05.2f}"
                end_time = f"{int(segment['end'] // 60):02d}:{segment['end'] % 60:05.2f}"
                confidence = segment.get('confidence', 'N/A')
                print(f"Segmento {i}: [{start_time}-{end_time}] '{segment['text'].strip()}' (confianza: {confidence})\n")
        else:
            print("\n✅ Transcripción completada (sin segmentos detallados).\n")
        
        os.unlink(tmp.name)  # Eliminar archivo temporal
        print("📌 Archivo temporal eliminado.")
        
        return result["text"]
