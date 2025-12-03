import os
import time

# Elimina archivos temporales más antiguos que max_age_hours horas.
def cleanup_temp_files(max_age_hours: int = 1) -> None:

    temp_dir = "app/temp"
    if not os.path.exists(temp_dir):
        return

    current_time = time.time()
    max_age_seconds = max_age_hours * 3600  # Edad máxima en horas para mantener archivos
    deleted_count = 0

    for filename in os.listdir(temp_dir):
        filepath = os.path.join(temp_dir, filename)
        
        if os.path.isfile(filepath):
            # Extraer timestamp del nombre del archivo (formato: audio_{timestamp}_{uuid}.wav)
            try:
                parts = filename.split('_')
                if len(parts) >= 2:
                    timestamp = float(parts[1])
                    if current_time - timestamp > max_age_seconds:
                        os.remove(filepath)
                        deleted_count += 1
                        print(f"Archivo temporal eliminado: {filename}")
            except (ValueError, IndexError, OSError) as e:
                print(f"Error procesando archivo {filename}: {e}")
                continue
    
    if deleted_count > 0:
        print(f"Limpieza completada: {deleted_count} archivos temporales eliminados")
    else:
        print("No se encontraron archivos temporales para eliminar")
