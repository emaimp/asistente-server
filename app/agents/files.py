import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from app.agents.agent import _analyze_file
from app.services import file_service


def _is_audio_name(filename: str) -> bool:
    """Return True if the file name has an audio extension."""
    return Path(filename).suffix.lower() in file_service.AUDIO_EXTS


async def _process_files(
    files: List,
    user_instruction: str,
    model_id: str,
    vision_model_id: str,
) -> List[Dict[str, Any]]:
    """Analyze each file and return metadata + LLM suggestions."""
    results = []
    tmp_dir = tempfile.mkdtemp(prefix="ai_service_")

    try:
        for upload_file in files:
            file_result = {
                "original_name": upload_file.filename,
                "status": "processed",
            }

            try:
                saved_path = await file_service.save_upload(upload_file, tmp_dir)
                file_type = file_service.detect_type(saved_path)
                info = file_service.get_file_info(saved_path)

                content = file_service.extract_content(saved_path)
                image_bytes = None

                if file_type == "image":
                    with open(saved_path, "rb") as f:
                        image_bytes = f.read()

                target_model = vision_model_id if file_type == "image" else model_id
                analysis = await _analyze_file(
                    user_instruction,
                    upload_file.filename,
                    file_type,
                    content,
                    image_bytes,
                    target_model,
                )

                file_result.update(
                    {
                        "file_type": file_type,
                        "mime_type": info["mime_type"],
                        "size_bytes": info["size_bytes"],
                        "analysis": analysis.get("analysis", ""),
                        "suggested_name": analysis.get("suggested_name"),
                        "suggested_folder": analysis.get("suggested_folder"),
                    }
                )

            except Exception as e:
                file_result["status"] = "error"
                file_result["error"] = str(e)

            results.append(file_result)

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return results
